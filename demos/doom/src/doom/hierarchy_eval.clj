(ns doom.hierarchy-eval
  "Separate pre-registered controlled evaluation for the opt-in hierarchy
  Doom arm (HIERARCHY-PREREGISTRATION.md). Commands:
    jolt -M:hierarchy shard --scenario basic --seed 1 --episodes 60 --out shard.edn
    jolt -M:hierarchy aggregate --shards-dir results/hierarchy/shards --out-dir results/hierarchy
    jolt -M:hierarchy latency --scenario defend_the_center --seed 1 --decisions 200
  Frozen reference comparisons read committed results/effectiveness-v5 and
  never modify accepted artifacts or defaults."
  (:require [doom.hierarchy :as hier]
            [doom.hierarchy-aggregate :as agg]
            [doom.hierarchy-eval-common :as common :refer [write-edn!]]
            [doom.rfn-eval :as rfn]
            [doom.scenarios :as sc]
            [doom.sensorimotor :as sm]
            [doom.shared-util :as shared :refer [mean parse-args quantile threshold-hit?]]
            [holon.sensorimotor.runtime :as rt]
            [holon.telemetry :as tel]))

(set! *unchecked-math* true)

(def arm common/arm)
(def seeds common/seeds)
(def scenarios common/scenarios)
(def episodes common/episodes)
(def block-size common/block-size)
(def out-dir common/out-dir)
(def frozen-path common/frozen-path)

(defn make-runtime
  "Construct the pre-registered hierarchy runtime for a scenario/session.
  Optional :hierarchy and :episode-reset? options default to true for the
  original hierarchy protocol; optional :model/:apical-input-size pass
  through to the generic adapter for model-size evaluations."
  ([scenario session] (make-runtime scenario session {}))
  ([scenario session {:keys [seed hierarchy episode-reset?] :as opts
                      :or {seed 1 hierarchy true episode-reset? true}}]
   (hier/make-runtime scenario session
                      (-> opts
                          (select-keys [:model :apical-input-size])
                          (assoc :seed seed :hierarchy hierarchy
                                 :episode-reset? episode-reset?)))))

(defn- inc-map [m k]
  (update m k (fnil inc 0)))

(defn- empty-precision []
  {:n 0 :raw-sum 0.0 :effective-sum 0.0 :gate-sum 0.0 :positive-count 0
   :attenuation-sums {:total-drive 0.0 :floor-proximity 0.0
                      :urgency 0.0 :surprise 0.0}})

(defn- empty-confidence []
  {:n 0 :margin-sum 0.0 :efe-confidence-sum 0.0
   :planning-uncertainty-sum 0.0})

(defn- empty-habitual []
  {:n 0 :confidence-sum 0.0 :selectivity-sum 0.0 :gap-sum 0.0
   :agree-count 0})

(defn- empty-events []
  {:kind-counts {} :selected-option-kinds {} :interrupt-causes {}
   :terminations 0 :termination-duration-sum 0.0
   :termination-duration-max 0.0 :interrupt-elapsed-sum 0.0
   :interrupt-elapsed-n 0 :relabel-events 0 :failure-events 0})

(defn- empty-consolidations []
  {:evaluations 0 :status-counts {} :reason-counts {}
   :candidate-sums {:n-basins 0.0 :diameter 0.0 :transitions 0.0}
   :candidate-n 0})

(defn- base-acc [r0]
  (merge (rfn/empty-step-acc)
         {:level-count-sum 0 :max-level-count 0
          :relational-steps 0 :level2-steps 0
          :active-level-counts {} :active-option-kinds {}
          :precision (empty-precision)
          :confidence (empty-confidence)
          :habitual (empty-habitual)
          :sojourn {:n 0 :sum 0 :max 0}
          :events (empty-events)
          :consolidations (empty-consolidations)
          :last-event-clock (long (get-in r0 [:hierarchy :clock :event-clock] 0))
          :last-consolidations
          (long (get-in r0 [:hierarchy :stats :consolidations] 0))}))

(defn- update-sojourn [soj levels]
  (let [vals (keep (fn [lvl]
                     (let [cur (:current lvl)]
                       (when (and (some? (:option cur))
                                  (some? (:basin cur)))
                         (long (or (:sojourn cur) 0)))))
                   levels)]
    (if (seq vals)
      {:n (inc (long (:n soj 0)))
       :sum (+ (double (:sum soj 0.0))
               (reduce + 0.0 (map double vals)))
       :max (max (long (:max soj 0)) (long (apply max vals)))}
      soj)))

(defn- update-levels [acc h]
  (let [levels (:levels h [])
        lc (count levels)
        active (long (get-in h [:active :top-level] 0))
        cur (get levels active)
        kind (or (get-in cur [:current :kind]) :none)]
    (-> acc
        (update :level-count-sum + lc)
        (update :max-level-count max lc)
        (update :relational-steps + (if (>= lc 2) 1 0))
        (update :level2-steps + (if (>= lc 3) 1 0))
        (update :active-level-counts inc-map active)
        (update :active-option-kinds inc-map kind)
        (update :sojourn update-sojourn (rest levels)))))

(defn- update-precision [acc h]
  (let [td (:top-down h)
        att (:attenuation td)
        eff (double (:precision-effective td 0.0))
        p (:precision acc)]
    (assoc acc :precision
           (-> p
               (update :n inc)
               (update :raw-sum + (double (:precision-raw td 0.0)))
               (update :effective-sum + eff)
               (update :gate-sum + (double (:gate att 0.0)))
               (update :positive-count + (if (pos? eff) 1 0))
               (update :attenuation-sums
                       (fn [m]
                         (reduce (fn [m2 k]
                                   (update m2 k + (double (get att k 0.0))))
                                 m
                                 [:total-drive :floor-proximity
                                  :urgency :surprise])))))))

(defn- relational-level [h]
  (some #(when (= :relational (:kind %)) %) (:levels h [])))

(defn- update-confidence [acc h]
  (if-let [c (:confidence (relational-level h))]
    (assoc acc :confidence
           (-> (:confidence acc)
               (update :n inc)
               (update :margin-sum + (double (:efe-margin c 0.0)))
               (update :efe-confidence-sum
                       + (double (:efe-confidence c 0.0)))
               (update :planning-uncertainty-sum
                       + (double (:planning-uncertainty c 0.0)))))
    acc))

(defn- update-habitual [acc r]
  (let [stats (hier/habitual-stats (:decision r))]
    (assoc acc :habitual
           (-> (:habitual acc)
               (update :n inc)
               (update :confidence-sum + (double (:confidence stats)))
               (update :selectivity-sum + (double (:selectivity stats)))
               (update :gap-sum + (double (:gap stats)))
               (update :agree-count + (if (:agreed? stats) 1 0))))))

(defn- record-termination [m ev]
  (-> m
      (update :terminations inc)
      (update :termination-duration-sum + (double (or (:duration ev) 0)))
      (update :termination-duration-max max (double (or (:duration ev) 0)))
      (cond-> (:relabel? ev) (update :relabel-events inc))
      (cond-> (:failure? ev) (update :failure-events inc))))

(defn- record-interrupt [m ev]
  (-> m
      (update-in [:interrupt-causes (:cause ev :unknown)] (fnil inc 0))
      (update :interrupt-elapsed-sum + (double (or (:elapsed ev) 0)))
      (update :interrupt-elapsed-n inc)))

(defn- record-event [m ev]
  (let [kind (:kind ev :unknown)
        m (update-in m [:kind-counts kind] (fnil inc 0))]
    (cond
      (= :option-selected kind)
      (update-in m [:selected-option-kinds (:option-kind ev :none)]
                 (fnil inc 0))
      (= :option-terminated kind) (record-termination m ev)
      (= :option-interrupted kind) (record-interrupt m ev)
      :else m)))

(defn- update-events [acc h]
  (let [old (long (:last-event-clock acc 0))
        new (long (get-in h [:clock :event-clock] 0))
        delta (- new old)
        es (if (pos? delta) (take-last delta (:events h)) [])
        ev (reduce record-event (:events acc) es)]
    (assoc acc :events ev :last-event-clock new)))

(defn- candidate-summary [h lc]
  (or (get-in lc [:spawn :candidate])
      (last (get-in h [:spawn :candidates]))))

(defn- record-consolidation [m h lc]
  (let [spawn (:spawn lc)
        status (or (:status spawn) :unknown)
        cand (candidate-summary h lc)
        m (-> m
              (update :evaluations inc)
              (update-in [:status-counts status] (fnil inc 0)))]
    (cond-> m
      (= :rejected status)
      (update :reason-counts
              #(reduce (fn [r x] (update r x (fnil inc 0)))
                       % (:reasons spawn)))
      (map? cand)
      (-> (update-in [:candidate-sums :n-basins] + (double (:n-basins cand 0)))
          (update-in [:candidate-sums :diameter] + (double (:diameter cand 0)))
          (update-in [:candidate-sums :transitions]
                     + (double (:transitions cand 0)))
          (update :candidate-n inc)))))

(defn- update-consolidations [acc h]
  (let [old (long (:last-consolidations acc 0))
        new (long (get-in h [:stats :consolidations] 0))]
    (if (> new old)
      (let [lc (get-in h [:consolidation :last-consolidation])
            c (:consolidations acc)]
        (assoc acc :last-consolidations new
               :consolidations
               (if (map? lc) (record-consolidation c h lc) c)))
      (assoc acc :last-consolidations new))))

(defn- step-acc [acc r]
  (let [acc (rfn/accumulate-step acc r)
        h (:hierarchy r)]
    (if h
      (-> acc
          (update-levels h)
          (update-precision h)
          (update-confidence h)
          (update-habitual r)
          (update-events h)
          (update-consolidations h))
      acc)))

(defn- h-snapshot [r]
  (when-let [h (:hierarchy r)]
    (hier/hierarchy-summary h)))

(def ^:private stat-keys
  [:spawns :splits :merges :interrupts :relabels :consolidations
   :boundary-crossings :events-processed :top-down-applied])

(defn- stats-delta [start end]
  (into {}
        (for [k stat-keys]
          [k (- (long (get-in end [:stats k] 0))
                (long (get-in start [:stats k] 0)))])))

(defn- step-diag [acc]
  {:steps (long (:steps acc 0))
   :level-count-sum (long (:level-count-sum acc 0))
   :max-level-count (long (:max-level-count acc 0))
   :relational-steps (long (:relational-steps acc 0))
   :level2-steps (long (:level2-steps acc 0))
   :active-level-counts (:active-level-counts acc {})
   :active-option-kinds (:active-option-kinds acc {})
   :precision (:precision acc)
   :confidence (:confidence acc)
   :habitual (:habitual acc)
   :sojourn (:sojourn acc)
   :events (:events acc)
   :consolidations (:consolidations acc)})

(defn- end-diag [start end]
  {:stats-delta (stats-delta (or start {}) (or end {}))
   :failures {:failure-count (- (double (:failure-count end 0.0))
                                (double (:failure-count start 0.0)))
              :damage-total (- (double (:damage-total end 0.0))
                               (double (:damage-total start 0.0)))}
   :final {:level-count (long (:level-count end 0))
           :max-level (long (:max-level end 0))
           :levels (:levels end [])
           :durations (:durations end)
           :spawn (:spawn end)
           :shock (:shock end)}})

(def ^:private empty-track
  {:n 0 :burst-sum 0.0 :pred-sum 0.0 :active-cols-sum 0.0 :active-cells-sum 0.0
   :goal-levels-sum 0 :goal-levels-max 0 :goal-bits-sum 0 :goal-bits-max 0
   :goal-level-steps 0})

(defn- goal-state-counts [r]
  (let [active (remove empty? (vals (:goal-sdrs (:hierarchy r) {})))]
    [(count active) (reduce + 0 (map count active))]))

(defn- track-step [track r]
  (let [act (tel/temporal-activity (:htm r))
        [levels bits] (goal-state-counts r)]
    (-> track
        (update :n inc)
        (update :burst-sum + (double (:burst-rate act 0.0)))
        (update :pred-sum + (double (:prediction-accuracy act 0.0)))
        (update :active-cols-sum + (double (:active-columns act 0)))
        (update :active-cells-sum + (double (:active-cells act 0)))
        (update :goal-levels-sum + (long levels))
        (update :goal-levels-max max (long levels))
        (update :goal-bits-sum + (long bits))
        (update :goal-bits-max max (long bits))
        (cond-> (pos? (long levels)) (update :goal-level-steps inc)))))

(defn- episode-outcome [scenario r0 opts]
  (let [max-steps (long (or (:max-steps scenario) 200))]
    (loop [r r0 n 0 acc (base-acc r0) track empty-track]
      (if (or (>= n max-steps) (and (pos? n) (rt/episode-end? r)))
        {:final r :acc acc :steps n :track track}
        (let [r' (rt/step r)
              track' (if (and (:track-activity? opts) (not (rt/episode-end? r')))
                       (track-step track r') track)]
          (recur r' (inc n) (step-acc acc r') track'))))))

(defn- track-diagnostics [opts track]
  (when (and (:track-activity? opts) (pos? (long (:n track 0))))
    (let [n (double (:n track))]
      {:tm-steps (long (:n track))
       :tm-prediction-accuracy (/ (double (:pred-sum track)) n)
       :tm-burst-rate (/ (double (:burst-sum track)) n)
       :tm-active-columns-mean (/ (double (:active-cols-sum track)) n)
       :tm-active-cells-mean (/ (double (:active-cells-sum track)) n)
       :goal-levels-mean (/ (double (:goal-levels-sum track)) n)
       :goal-levels-max (long (:goal-levels-max track))
       :goal-bits-mean (/ (double (:goal-bits-sum track)) n)
       :goal-bits-max (long (:goal-bits-max track))
       :goal-level-step-fraction (/ (double (:goal-level-steps track)) n)})))

(defn- row-goal-blocks [opts track final]
  (let [gb (hier/goal-block-summary (:hierarchy final))
        t (track-diagnostics opts track)]
    (cond-> gb
      t (assoc :peak-goal-levels (:goal-levels-max t)
               :peak-sdr-bits (:goal-bits-max t)
               :mean-goal-levels-step (:goal-levels-mean t)
               :mean-sdr-bits-step (:goal-bits-mean t)
               :goal-level-steps (long (Math/round (* (double (:goal-level-step-fraction t))
                                                      (long (:tm-steps t)))))
               :steps (long (:tm-steps t))))))

(defn- row-hierarchy-diag [{:keys [acc start end final opts track]}]
  (let [hdiag (merge (step-diag acc) (end-diag start end))]
    (cond-> hdiag
      (:goal-blocks? opts)
      (assoc :goal-blocks (row-goal-blocks opts track final)))))

(defn- row-diagnostics [{:keys [acc final start end opts track]}]
  (let [base (rfn/episode-diagnostics acc final)
        base (if-let [t (track-diagnostics opts track)]
               (-> base
                   (assoc :tm-prediction-accuracy (:tm-prediction-accuracy t))
                   (assoc :tm-burst-rate (:tm-burst-rate t))
                   (assoc :tm-activity t))
               base)]
    (if (get opts :include-hierarchy? true)
      (assoc base :hierarchy
             (row-hierarchy-diag {:acc acc :start start :end end
                                  :final final :opts opts :track track}))
      base)))

(defn- episode-row [scenario seed episode
                    {:keys [final acc steps start end opts track]}]
  (let [fs (long (or (:frame-skip scenario) 4))
        raw (double (get-in final [:env :episode-raw-reward] 0.0))
        diag (row-diagnostics {:acc acc :final final :start start
                               :end end :opts opts :track track})]
    {:scenario (:id scenario)
     :arm (or (:arm opts) arm)
     :policy (or (:policy opts) :sensorimotor-hierarchy)
     :seed seed :episode episode :config-hash (:config-hash scenario)
     :reward raw :shaped-reward (double (:shaped-reward acc))
     :steps (long steps) :frames (* (long steps) fs)
     :done? (boolean (rt/episode-end? final))
     :reached? (threshold-hit? scenario raw)
     :block (* (long block-size) (quot (long episode) (long block-size)))
     :diagnostics diag}))

(defn run-episode-opts [{:keys [scenario r0 seed episode opts]}]
  (let [start (h-snapshot r0)
        {:keys [final acc steps track]} (episode-outcome scenario r0 opts)
        end (h-snapshot final)
        row (episode-row scenario seed episode
                         {:final final :acc acc :steps steps
                          :start start :end end :opts opts :track track})]
    {:final final :row row}))

(defn run-episode
  "Run one episode on an existing hierarchy runtime. Returns {:final :row}."
  [scenario r0 seed episode]
  (run-episode-opts {:scenario scenario :r0 r0 :seed seed
                     :episode episode :opts {}}))

(defn run-shard
  "Run episodes 0..(dec episodes) for one scenario/seed on a persistent
  runtime. Options :arm/:policy/:hierarchy/:episode-reset?/:include-hierarchy?/
  :goal-blocks? default to the original hierarchy protocol."
  ([scenario-id seed episodes-n] (run-shard scenario-id seed episodes-n {}))
  ([scenario-id seed episodes-n opts]
   (let [scenario (sc/load-scenario scenario-id)
         session (sm/sidecar-session scenario seed)]
     (try
       (let [r0 (make-runtime scenario session (assoc opts :seed seed))
             eps (long episodes-n)]
         (loop [r r0 ep 0 rows []]
           (if (>= ep eps)
             {:scenario (:id scenario)
              :config-hash (:config-hash scenario)
              :seed seed :arm (or (:arm opts) arm)
              :episodes eps :rows rows}
             (let [{:keys [final row]}
                   (run-episode-opts {:scenario scenario :r0 r :seed seed
                                      :episode ep :opts opts})]
               (recur final (inc ep) (conj rows row))))))
       (finally ((:close! session)))))))

;; --- latency ---------------------------------------------------------------

(defn- ms-stats [xs]
  (if (seq xs)
    {:decisions (count xs) :mean-ms (mean xs)
     :median-ms (quantile xs 0.5) :p99-ms (quantile xs 0.99)}
    {:decisions 0 :mean-ms 0.0 :median-ms 0.0 :p99-ms 0.0}))

(defn- collect-latency [r0 max-steps target]
  (loop [r r0 n-ep 0 times [] bnd []]
    (if (>= (count times) target)
      {:times times :bnd bnd}
      (if (or (>= n-ep max-steps) (and (pos? n-ep) (rt/episode-end? r)))
        (recur r 0 times bnd)
        (let [boundary? (boolean (get-in r [:env :episode-start?]))
              t (System/nanoTime)
              r' (rt/step r)
              dt (/ (double (- (System/nanoTime) t)) 1.0e6)]
          (recur r' (inc n-ep)
                 (if boundary? times (conj times dt))
                 (if boundary? (conj bnd dt) bnd)))))))

(defn measure-latency
  "Measure persistent runtime step and episode-boundary wall times until
  `decisions` total steps are collected. Optional runtime options match
  `make-runtime` (:hierarchy/:episode-reset?)."
  ([scenario-id seed decisions]
   (measure-latency scenario-id seed decisions {}))
  ([scenario-id seed decisions opts]
   (let [scenario (sc/load-scenario scenario-id)
         session (sm/sidecar-session scenario seed)
         max-steps (long (or (:max-steps scenario) 200))]
     (try
       (let [t0 (System/nanoTime)
             r0 (make-runtime scenario session (assoc opts :seed seed))
             init-ms (/ (double (- (System/nanoTime) t0)) 1.0e6)
             {:keys [times bnd]} (collect-latency r0 max-steps
                                                  (long decisions))]
         {:scenario (keyword scenario-id) :seed seed
          :decisions (count times) :episodes (count bnd)
          :runtime-init-ms init-ms
          :runtime-step (ms-stats times)
          :episode-boundary (ms-stats bnd)})
       (finally ((:close! session)))))))

;; --- CLI -------------------------------------------------------------------

(defn- shard-cmd [opts]
  (let [sid (keyword (or (:scenario opts) "basic"))
        seed (long (parse-long (str (or (:seed opts) 1))))
        eps (long (parse-long (str (or (:episodes opts) episodes))))
        out (or (:out opts)
                (str out-dir "/shards/" (name sid) "-seed" seed ".edn"))
        shard (run-shard sid seed eps)]
    (write-edn! out shard)
    (println "wrote shard" out "rows" (count (:rows shard)))))

(defn- aggregate-cmd [opts]
  (let [dir (or (:shards-dir opts) (str out-dir "/shards"))
        out (or (:out-dir opts) out-dir)
        res (agg/aggregate dir out
                           :commit (or (:commit opts)
                                       (System/getenv "HIERARCHY_COMMIT"))
                           :shard-commit (or (:shard-commit opts)
                                             (System/getenv "HIERARCHY_SHARD_COMMIT")))]
    (println "aggregated" (:rows res) "rows to" out)
    (doseq [sid scenarios]
      (let [s (get-in res [:summary :arms arm sid])]
        (when s
          (println (format "%-18s mean %.3f reached %d/%d"
                           (name sid) (double (:mean-reward s))
                           (long (:reached s)) (long (:n s)))))))))

(defn- latency-cmd [opts]
  (let [sid (or (:scenario opts) "defend_the_center")
        seed (long (parse-long (str (or (:seed opts) 1))))
        n (long (parse-long (str (or (:decisions opts) 200))))
        out (or (:out opts) (str out-dir "/latency.edn"))
        res (measure-latency sid seed n)]
    (write-edn! out res)
    (println "wrote latency" out (pr-str res))))

(def ^:private command-table
  {"shard" shard-cmd "aggregate" aggregate-cmd "latency" latency-cmd})

(defn -main [& args]
  (let [cmd (first args)
        opts (parse-args (rest args))]
    (if-let [run (get command-table cmd)]
      (run opts)
      (do (println "usage: jolt -M:hierarchy {shard|aggregate|latency} [options]")
          (System/exit 2)))))
