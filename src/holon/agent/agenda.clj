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

(defn- concern-score [weights e tick]
  (let [age (max 0 (- (long tick) (long (:created-tick e 0))))
        decay (* (double (:decay-rate weights 0.0)) (double age))
        base (+ (* (double (get-in weights [:weights :drive] 1.0)) (double (:drive e 0.0)))
                (* (double (get-in weights [:weights :magnitude] 1.0)) (double (:magnitude e 0.0)))
                (* (double (get-in weights [:weights :surprise] 0.5)) (double (:surprise e 0.0)))
                (* (double (get-in weights [:weights :assoc] 0.25)) (double (:assoc e 0.0)))
                (* (double (get-in weights [:weights :curiosity] 0.5)) (double (:curiosity e 0.0)))
                (- (* (double (get-in weights [:weights :cost] 1.0)) (double (:cost e 0.0))))
                (- (min (double (:aging-cap weights 2.0))
                        (* (double (:aging-rate weights 0.01)) (double age))))
                (- decay))]
    (max 0.0 base)))

(defn- ranked-entries [agenda]
  (let [tick (:tick agenda)
        entries (for [[id e] (:entries agenda)
                      :when (contains? #{:pending :active :deferred :blocked} (:status e))]
                  (assoc e :id id :score (concern-score agenda e tick)))]
    (vec (sort-by (fn [e] [(- (double (:score e))) (str (:id e))]) entries))))

(defn ranking
  "Ranked concern entries (score recomputed for current tick)."
  [agenda]
  (ranked-entries agenda))

(defn top-concern [agenda] (first (ranking agenda)))
(defn focus [agenda k] (vec (take (long k) (map :id (ranking agenda)))))

(defn update-agenda
  "Advance agenda one tick with candidate updates map id -> fields (stable id
  required in fields when new). Candidates upsert status :pending; active
  concern stays unless resolved/expired/blocked or challenger score >= active
  + :hysteresis (respecting :cooldown); entries below floor or TTL expire with
  recorded reason; capacity evicts only lowest below-floor/expired entries.
  Returns agenda'."
  [agenda candidates]
  (let [tick (inc (long (:tick agenda 0)))
        max-e (long (:max-entries agenda 64))
        floor (double (:floor agenda 0.05))
        ttl (long (:ttl agenda 200))
        entry0 (reduce
                (fn [m [id c]]
                  (let [old (get m id)
                        e (merge old c)
                        e (if old
                            (assoc e :updated-tick tick :age (max 0 (- tick (long (:created-tick old tick))))
                                   :status (if (= :resolved (:status old)) :pending (:status old)))
                            (assoc e :created-tick tick :updated-tick tick :age 0
                                   :status (or (:status c) :pending)))]
                    (assoc m id e)))
                (:entries agenda) candidates)
        ticked (assoc agenda :tick tick :entries entry0)
        scored (into {}
                     (for [[id e] entry0
                           :let [s (concern-score ticked e tick)
                                 expired? (> (- tick (long (:updated-tick e tick))) ttl)
                                 status (cond
                                          (= :resolved (:status e)) :resolved
                                          expired? :expired
                                          (and (= :pending (:status e))
                                               (< s floor)) :expired
                                          (< s floor) (:status e)
                                          :else (:status e))
                                 e' (assoc e :id id :score s :status status
                                           :resolution-reason (when (= :expired status)
                                                                (if expired? :ttl :below-floor)))]]
                       [id e']))
        cooldowns (:cooldowns agenda)
        ranked (vec (sort-by (fn [e] [(- (double (:score e))) (str (:id e))])
                             (filter #(contains? #{:pending :active :deferred :blocked} (:status %))
                                     (vals scored))))
        active-id (:active ticked)
        active (when active-id (get scored active-id))
        active-ok? (and active (contains? #{:pending :active} (:status active)))
        challenger (first ranked)
        cd? (<= (long tick) (long (get cooldowns active-id 0)))
        challenger-wins? (and challenger
                               (not= (:id challenger) active-id)
                               (not cd?)
                               (or (not active-ok?)
                                   (>= (double (:score challenger))
                                       (+ (double (:score (or active {:score 0.0})))
                                          (double (:hysteresis agenda 0.15))))))
        chosen (cond
                 (not active-ok?) (or (:id challenger) nil)
                 challenger-wins? (:id challenger)
                 :else active-id)
        entries' (cond-> scored
                   (and active-id (not= chosen active-id))
                   (assoc active-id (assoc (get scored active-id) :status :pending)))
        entries' (if (and chosen (= chosen (:id challenger)))
                   (assoc entries' chosen (assoc (get entries' chosen) :status :active))
                   entries')
        entries' (if (and chosen (contains? entries' chosen))
                   (assoc entries' chosen
                          (assoc (get entries' chosen) :status :active
                                 :score (concern-score ticked (get entries' chosen) tick)))
                   entries')
        ;; capacity: evict only expired/floor entries, lowest score first
        live-count (count entries')
        entries' (if (<= live-count max-e)
                   entries'
                   (let [evictable (sort-by (fn [[_ e]] [(:score e) (str (:id e))])
                                            (filter (fn [[_ e]] (contains? #{:expired} (:status e)))
                                                    entries'))
                         need (- live-count max-e)
                         victims (set (map first (take need evictable)))]
                     (into {} (remove (fn [[id _]] (contains? victims id)) entries'))))
        overflow (+ (long (:overflow agenda 0))
                    (max 0 (- live-count max-e)))
        log (vec (take 128
                       (concat (:log agenda)
                               (for [[id e] entries'
                                     :when (= :expired (:status e))]
                                 {:tick tick :id id :kind :expired
                                  :reason (:resolution-reason e)}))))]
    (assoc ticked :entries entries' :active chosen
           :active-since (if (= chosen active-id) (long (:active-since ticked 0)) tick)
           :log log :overflow overflow)))

(defn resolve-concern
  "Mark concern resolved with evidence; clears active if matching and sets
  cooldown until tick + :cooldown."
  [agenda id evidence]
  (let [tick (:tick agenda)
        entries (update (:entries agenda) id
                        (fn [e] (when e (assoc e :status :resolved :evidence evidence
                                               :resolution-reason :resolved))))]
    (cond-> (assoc agenda :entries (or entries {}))
      (= id (:active agenda))
      (assoc :active nil
             :cooldowns (assoc (:cooldowns agenda) id (+ tick (long (:cooldown agenda 2))))))))
