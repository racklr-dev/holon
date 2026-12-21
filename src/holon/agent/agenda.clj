(ns holon.agent.agenda
  "Generic ranked priority agenda with decay, aging, hysteresis, TTL expiry and
  bounded capacity. One ordered concern backlog ranks homeostatic drives,
  sensory magnitude/surprise, bounded associations, curiosity uncertainty and
  costs using a single deterministic score; ECAN attention remains the
  salience currency and focus/decision consume the active/top ranked agenda.
  EDN-safe, deterministic by [-score id] with no RNG."
  (:require [holon.numeric :as numeric]))

(set! *unchecked-math* true)

(def schema-version 1)

(def defaults
  {:max-entries 64 :floor 0.05 :decay-rate 0.02 :aging-rate 0.01
   :aging-cap 2.0 :hysteresis 0.15 :cooldown 2 :ttl 200
   :weights {:drive 1.0 :magnitude 1.0 :surprise 0.5 :assoc 0.25
             :curiosity 0.5 :cost 1.0}})

(defn make-agenda
  "Create agenda state. Options: :max-entries, :floor, :decay-rate,
  :aging-rate, :aging-cap, :hysteresis, :cooldown, :ttl, :weights."
  ([] (make-agenda {}))
  ([opts]
   (let [cfg (merge defaults opts)
         w (merge (:weights defaults) (:weights opts))]
     (assoc cfg :schema-version schema-version :weights w :tick 0 :active nil :active-since 0
            :cooldowns {} :entries {} :log [] :overflow 0))))

(defn- waiting-age [e tick]
  (max 0 (- (long tick)
            (long (:age-base-tick e (:created-tick e 0))))))

(defn- stale-age [e tick]
  (max 0 (- (long tick)
            (long (:updated-tick e (:age-base-tick e (:created-tick e 0)))))))

(defn- concern-score [agenda e tick]
  (let [age (waiting-age e tick)
        stale (stale-age e tick)
        aging (if (= :pending (:status e))
                (min (double (:aging-cap agenda 2.0))
                     (* (double (:aging-rate agenda 0.01)) (double age)))
                0.0)
        decay (* (double (:decay-rate agenda 0.0)) (double stale))
        w (:weights agenda)
        base (+ (* (double (get-in w [:drive] 1.0)) (double (:drive e 0.0)))
                (* (double (get-in w [:magnitude] 1.0)) (double (:magnitude e 0.0)))
                (* (double (get-in w [:surprise] 0.5)) (double (:surprise e 0.0)))
                (* (double (get-in w [:assoc] 0.25)) (double (:assoc e 0.0)))
                (* (double (get-in w [:curiosity] 0.5)) (double (:curiosity e 0.0)))
                (- (* (double (get-in w [:cost] 1.0)) (double (:cost e 0.0)))))]
    (max 0.0 (+ base aging (- decay)))))

(defn- ranked-entries [agenda]
  (let [tick (:tick agenda)
        entries (for [[id e] (:entries agenda)
                      :when (contains? #{:pending :active} (:status e))]
                  (assoc e :id id :score (concern-score agenda e tick)
                         :age (waiting-age e tick)))]
    (vec (sort-by (fn [e] [(- (double (:score e))) (str (:id e))]) entries))))

(defn ranking
  "Ranked concern entries (score recomputed for current tick)."
  [agenda]
  (ranked-entries agenda))

(defn top-concern [agenda] (first (ranking agenda)))
(defn focus [agenda k] (vec (take (long k) (map :id (ranking agenda)))))

(defn- cooling? [cooldowns tick id]
  (<= (long tick) (long (get cooldowns id 0))))

(defn- prune-cooldowns [cooldowns tick]
  (into {}
        (filter (fn [[_ expiry]]
                  (<= (long tick) (long expiry)))
                cooldowns)))

(defn- eviction-key [[id e]]
  [(case (:status e)
     :expired 0
     :resolved 1
     2)
   (double (:score e 0.0))
   (str id)])

(defn- below-floor? [status score floor]
  (and (contains? #{:pending :active} status)
       (< (double score) (double floor))))

(defn update-agenda
  "Advance agenda one tick with candidate updates map id -> fields (stable id
  required in fields when new). Candidates upsert status :pending (reopening
  resolved/expired entries); active concern stays unless resolved/expired/
  blocked or challenger score >= active + :hysteresis (respecting per-id
  :cooldown); only :pending waiting concerns accrue aging lift (active gets
  zero aging and its age base resets while active, and active -> pending
  starts a fresh waiting baseline); recurring candidate refresh preserves
  waiting age (:age-base-tick) unless reopened or status/kind changes; pending
  and active entries below floor expire with :below-floor reason (deferred and
  blocked are protected from floor expiry), TTL expiry records :ttl; capacity
  keeps total entries <= :max-entries (prefer expired/resolved/lowest score,
  never the active concern); log keeps the latest 128 transition events.
  Returns agenda'."
  [agenda candidates]
  (let [tick (inc (long (:tick agenda 0)))
        max-e (max 1 (long (:max-entries agenda 64)))
        floor (double (:floor agenda 0.05))
        ttl (long (:ttl agenda 200))
        entry0 (reduce
                (fn [m [id c]]
                  (let [old (get m id)
                        e (merge old c)]
                    (if old
                      (let [old-status (:status old)
                            reopened? (contains? #{:resolved :expired} old-status)
                            candidate-status (:status c)
                            pinned-status (contains? #{:resolved :expired
                                                       :deferred :blocked}
                                                     candidate-status)
                            status (cond
                                     pinned-status candidate-status
                                     reopened? :pending
                                     :else old-status)
                            reset-wait? (or reopened?
                                            (not= status old-status)
                                            (and (contains? c :kind)
                                                 (not= (:kind c) (:kind old))))
                            base (if reset-wait?
                                   tick
                                   (long (:age-base-tick old
                                                         (:created-tick old tick))))]
                        ;; Candidate refresh updates activity/TTL (updated-tick)
                        ;; but waiting-since only resets on reopen/status/kind
                        ;; change so continuously pending concerns keep aging.
                        (assoc m id (assoc e
                                           :updated-tick tick
                                           :age-base-tick base
                                           :age (max 0 (- tick base))
                                           :status status)))
                      (assoc m id (assoc e
                                         :created-tick tick
                                         :updated-tick tick
                                         :age-base-tick tick
                                         :age 0
                                         :status (or (:status c) :pending))))))
                (:entries agenda) candidates)
        ticked (assoc agenda :tick tick :entries entry0)
        scored (into {}
                     (for [[id e] entry0
                           :let [s (concern-score ticked e tick)
                                 expired? (> (- tick (long (:updated-tick e tick))) ttl)
                                 status (cond
                                          (= :resolved (:status e)) :resolved
                                          expired? :expired
                                          (below-floor? (:status e) s floor) :expired
                                          :else (:status e))
                                 reason (cond
                                          (= :resolved status) (:resolution-reason e)
                                          (= :expired status)
                                          (if expired? :ttl :below-floor))]]
                       [id (assoc e :id id :score s :status status
                                  :age (waiting-age e tick)
                                  :resolution-reason reason)]))
        cooldowns (:cooldowns agenda)
        ranked (vec (sort-by (fn [e] [(- (double (:score e))) (str (:id e))])
                             (filter #(contains? #{:pending :active}
                                                 (:status %))
                                     (vals scored))))
        active-id (:active ticked)
        active (when active-id (get scored active-id))
        active-ok? (and active
                        (contains? #{:pending :active} (:status active))
                        (not (cooling? cooldowns tick active-id)))
        challengers (filterv #(not (cooling? cooldowns tick (:id %))) ranked)
        challenger (first (if (and active-ok? (= (:id (first challengers)) active-id))
                            (rest challengers)
                            challengers))
        challenger-wins? (and challenger
                               (not= (:id challenger) active-id)
                               (or (not active-ok?)
                                   (>= (double (:score challenger))
                                       (+ (double (:score (or active {:score 0.0})))
                                          (double (:hysteresis agenda 0.15))))))
        chosen (cond
                 (and active-ok? (not challenger-wins?)) active-id
                 challenger (:id challenger)
                 active-ok? active-id
                 :else nil)
        entries1 (cond-> scored
                   (and active-id (not= chosen active-id)
                        (contains? #{:pending :active}
                                   (:status (get scored active-id))))
                   (assoc active-id
                          (let [e (assoc (get scored active-id)
                                         :status :pending
                                         :age-base-tick tick :age 0)]
                            (assoc e :score (concern-score ticked e tick))))
                   (and chosen (contains? scored chosen))
                   (assoc chosen
                          (let [e (assoc (get scored chosen)
                                         :status :active
                                         :age-base-tick tick :age 0)]
                            (assoc e :score (concern-score ticked e tick)))))
        ;; capacity: evict expired/resolved first, then lowest score; never active
        [entries' evicted]
        (if (<= (count entries1) max-e)
          [entries1 0]
          (let [need (- (count entries1) max-e)
                evictable (sort-by eviction-key
                                   (remove (fn [[id _]] (= id chosen)) entries1))
                victims (set (map first (take need evictable)))]
            [(into {} (remove (fn [[id _]] (contains? victims id)) entries1))
             (count victims)]))
        old-status (fn [id] (get-in agenda [:entries id :status]))
        transition-events
        (concat
         (for [[id e] scored
               :let [old (old-status id)
                     st (:status e)]
               :when (and (contains? #{:resolved :expired} old)
                          (= :pending (:status (get entry0 id))))]
           {:tick tick :id id :kind :reopened :reason :reopened})
         (for [[id e] scored
               :let [old (old-status id)]
               :when (and (= :expired (:status e))
                          (not= :expired old))]
           {:tick tick :id id :kind :expired
            :reason (:resolution-reason e)}))
        log (vec (take-last 128 (concat (:log agenda) transition-events)))]
    (assoc ticked :entries entries' :active chosen
           :active-since (if (= chosen active-id) (long (:active-since ticked 0)) tick)
           :cooldowns (prune-cooldowns cooldowns tick)
           :log log :overflow (+ (long (:overflow agenda 0)) (long evicted)))))

(defn resolve-concern
  "Mark concern resolved with evidence; clears active if matching and sets
  cooldown until tick + :cooldown for the resolved id."
  [agenda id evidence]
  (let [tick (:tick agenda)
        entries (:entries agenda)]
    (if-let [e (get entries id)]
      (let [newly? (not= :resolved (:status e))]
        (cond-> (assoc-in agenda [:entries id]
                          (assoc e :status :resolved :evidence evidence
                                 :resolution-reason :resolved))
          (= id (:active agenda)) (assoc :active nil)
          true (assoc-in [:cooldowns id]
                         (+ tick (long (:cooldown agenda 2))))
          newly?
          (update :log (fn [log]
                         (vec (take-last
                               128
                               (conj (vec log)
                                     {:tick tick :id id :kind :resolved
                                      :reason :resolved})))))))
      agenda)))
