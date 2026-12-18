(ns doom.spatial-e4
  "S1 E4 Doom tracker calibration/metrics and D2 agent A/B. Adapter-only;
  official scenarios unchanged; no engine defaults."
  (:require [clojure.data.json :as json]
            [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [doom.actions :as actions]
            [doom.agent :as agent]
            [doom.classify :as classify]
            [doom.env :as denv]
            [doom.run :as run]
            [doom.scenarios :as sc]
            [doom.spatial-tracker :as st]
            [holon.agent.env :as env]
            [holon.agent.loop :as loop]
            [holon.rng :as rng]
            [holon.spatial :as spatial]))

(def half-fov-deg 45.0)
(def seeds [1 2 3 4 5])
(def episodes 12)

(defn- mean [xs]
  (if (seq xs)
    (/ (reduce + 0.0 (map double xs)) (double (count xs)))
    0.0))

(defn- median [xs]
  (let [sv (vec (sort (map double xs)))
        n (count sv)]
    (if (zero? n)
      0.0
      (if (odd? n)
        (double (nth sv (quot n 2)))
        (* 0.5 (+ (double (nth sv (dec (quot n 2))))
                  (double (nth sv (quot n 2)))))))))

(defn- quantile [xs p]
  (let [sv (vec (sort (map double xs)))
        n (count sv)]
    (if (pos? n)
      (double (nth sv (max 0 (min (dec n)
                                  (long (Math/floor (* (double p) (dec n))))))))
      0.0)))

(defn label-bearing-deg
  "Label center horizontal offset normalized to [-1,1] * fixed 45 deg FOV."
  [label screen-width]
  (let [x (double (or (:x label) 0.0))
        w (double (or (:w label) 0.0))
        cx (+ x (/ w 2.0))
        half (/ (double screen-width) 2.0)
        norm (max -1.0 (min 1.0 (/ (- cx half) (max 1.0 half))))]
    (* norm half-fov-deg)))

(defn- valid-obs? [o]
  (and (map? o)
       (#{:left :right} (:turn o))
       (number? (:delta-bearing-deg o))
       (pos? (long (or (:tics o) 0)))))

(defn turn-rate-validation
  "Fit calibrated rate on first 6 decisions; validate on held-out last 6.
  Returns {:ok :n-fit :n-validation :turn-rate :left-median :right-median
  :iqr :validation-mae-deg :validation-median-deg}."
  [observations]
  (let [obs (vec observations)
        fit-raw (take 6 obs)
        val-raw (drop 6 obs)
        fit-obs (vec (filter valid-obs? fit-raw))
        val-obs (vec (filter valid-obs? val-raw))
        fit (st/turn-rate-from-observations fit-obs)
        rate (:turn-rate fit)
        errs (when (and (:ok fit) rate)
               (vec (for [o val-obs]
                      (Math/abs (- (* (Math/abs (double (:delta-bearing-deg o)))
                                      (/ (double (max 1 (long (:tics o))))))
                                   (* (double rate) (double (long (:tics o)))))))))
        ;; error in degrees = abs(|observed delta| - rate*tics)
        deg-errs (when (and (:ok fit) rate)
                   (vec (for [o val-obs]
                          (Math/abs (- (Math/abs (double (:delta-bearing-deg o)))
                                       (* (double rate)
                                          (double (long (:tics o)))))))))]
    (merge fit
           {:n-fit (count fit-obs)
            :n-validation (count val-obs)
            :ok (boolean (and (:ok fit) (>= (count fit-obs) 4)))
            :turn-rate (when (:ok fit) rate)
            :validation-mae-deg (when (seq deg-errs) (mean deg-errs))
            :validation-median-deg (when (seq deg-errs) (median deg-errs))})))

(defn path-integration-error-stats
  "Predicted post-turn bearing = pre + dir*rate*tics (left +, right -);
  report error in degrees and distance-bucket match fraction."
  [turn-rate observations]
  (let [valid (vec (filter (fn [o]
                             (and (map? o)
                                  (#{:left :right} (:turn o))
                                  (number? (:pre-bearing-deg o))
                                  (number? (:post-bearing-deg o))
                                  (pos? (long (or (:tics o) 0)))))
                           observations))
        errs (vec (for [o valid
                        :let [dir (if (= :left (:turn o)) 1.0 -1.0)
                              pred (+ (double (:pre-bearing-deg o))
                                      (* dir (double turn-rate)
                                         (double (long (:tics o)))))
                              obs (double (:post-bearing-deg o))]]
                    (Math/abs (- pred obs))))
        dm (vec (for [o valid :when (contains? o :distance-match?)]
                  (if (:distance-match? o) 1.0 0.0)))]
    {:n (count valid)
     :mean-error-deg (when (seq errs) (mean errs))
     :median-error-deg (when (seq errs) (median errs))
     :p90-error-deg (when (seq errs) (quantile errs 0.9))
     :distance-n (count dm)
     :distance-match-rate (when (seq dm) (mean dm))}))

(defn identity-persistence-stress
  "8 deterministic occlusion/reappearance trials; returns persistence rate."
  [turn-rate]
  (let [classes [:enemy :health :ammo]
        trials (vec (for [i (range 8)]
                      {:class (nth classes (mod i 3))
                       :bearing (* 0.15 (- (mod i 5) 2))
                       :distance (nth [:near :mid :far] (mod i 3))}))
        results
        (vec (for [{:keys [class bearing distance]} trials]
               (let [base (st/make-tracker {:turn-rate turn-rate})
                     det {:class class :bearing bearing :distance distance}
                     a {:turn :still :tics 4}
                     t1 (reduce (fn [tr _] (st/track-step tr a [det])) base (range 6))
                     id0 (some #(when (= class (:class %)) (:id %)) (:tracks t1))
                     t2 (reduce (fn [tr _] (st/track-step tr a [])) t1 (range 4))
                     t3 (st/track-step t2 a [det])
                     id1 (some #(when (= class (:class %)) (:id %)) (:tracks t3))]
                 (and (some? id0) (= id0 id1)))))]
    {:n (count results)
     :persisted (count (filter true? results))
     :rate (/ (double (count (filter true? results))) (double (max 1 (count results))))}))

(defn off-path-bit-identity-check
  "Checks tracker-off base width/bit identity and tracker-on offset [627,827)."
  []
  (let [base (long-array (range 40))
        base-copy (long-array base)
        off (st/append-where-block base nil)
        tr (st/make-tracker {:turn-rate 1.25 :heading-integration? false})
        tr (st/track-step tr {:turn :still :tics 4}
                          [{:class :enemy :bearing 0.0 :distance :near}])
        on (st/append-where-block base tr)]
    (and (= (vec base-copy) (vec off))
         (= (vec base-copy) (vec base))
         (= (vec base) (vec (filter #(< (long %) (long st/d2-base-width)) (vec on))))
         (every? #(and (>= (long %) (long st/where-offset))
                       (< (long %) (long (+ st/where-offset st/where-width))))
                 (filter #(>= (long %) (long st/d2-base-width)) (vec on))))))

;; --- sidecar probes ----------------------------------------------------------

(defn- label-signature [label]
  [(:name label) (long (or (:w label) 0)) (long (or (:h label) 0))])

(defn- label-distance [label scenario]
  (let [[near mid] (or (:distance-thresholds scenario) [30.0 16.0])
        s (max (double (or (:w label) 0)) (double (or (:h label) 0)))]
    (cond (>= s (double near)) :near
          (>= s (double mid)) :mid
          :else :far)))

(defn- label-size-cost [l r]
  (let [w1 (double (max 1 (long (or (:w l) 1))))
        h1 (double (max 1 (long (or (:h l) 1))))
        w2 (double (max 1 (long (or (:w r) 1))))
        h2 (double (max 1 (long (or (:h r) 1))))]
    (+ (Math/abs (- 1.0 (/ w2 w1)))
       (Math/abs (- 1.0 (/ h2 h1))))))

(defn- label-pairs
  "One-to-one greedy match of visible labels before/after by same :name and
  smallest relative bbox size change (actual sidecar label bbox sizes vary
  slightly with view perspective under turns)."
  [raw-before raw-after scenario]
  (let [width (double (or (:screen-width scenario) 160))
        bs (vec (:labels raw-before []))
        as (vec (:labels raw-after []))
        cands (vec
               (sort-by (fn [[c _ _]] c)
                        (for [i (range (count bs))
                              j (range (count as))
                              :let [l (nth bs i) r (nth as j)]
                              :when (= (:name l) (:name r))]
                          [(label-size-cost l r) i j])))
        chosen
        (loop [cs cands used-b #{} used-a #{} out []]
          (if (empty? cs)
            out
            (let [[c i j] (first cs)]
              (if (or (contains? used-b i) (contains? used-a j))
                (recur (rest cs) used-b used-a out)
                (recur (rest cs) (conj used-b i) (conj used-a j)
                       (conj out [c (nth bs i) (nth as j)]))))))]
    (for [[cost l r] chosen]
      {:name (:name l)
       :match-cost (double cost)
       :pre-bearing-deg (label-bearing-deg l width)
       :post-bearing-deg (label-bearing-deg r width)
       :pre-distance (label-distance l scenario)
       :post-distance (label-distance r scenario)
       :distance-match? (= (label-distance l scenario)
                           (label-distance r scenario))})))

(defn- action-for-turn [groups turn]
  (mapv (fn [{:keys [id values]}]
          (let [v (case id
                    :turn turn
                    :move :still
                    :fire :off
                    :strafe :still
                    :use :off
                    (first values))]
            (max 0 (.indexOf ^java.util.List (vec values) v))))
        groups))

(defn run-turn-probe
  "Run sidecar turn decisions on a scenario; returns decisions :observations
  (nil when no matching visible label pair), raw frames and action indices."
  [scenario-id seed n-turns]
  (let [scenario (sc/load-scenario scenario-id)
        config (assoc scenario :seed seed :frame-skip 4)
        e (denv/sidecar-env config)
        groups (actions/make-groups (:action-groups scenario))
        turns (vec (for [i (range n-turns)] (if (even? i) :left :right)))]
    (try
      (env/reset-env e)
      (let [raw0 @(:latest-raw e)
            result
            (loop [i 0 prev raw0 obs [] raws [raw0] acts []]
              (if (< i (long n-turns))
                (let [turn (nth turns i)
                      act (action-for-turn groups turn)
                      _ (env/step-env e act)
                      raw @(:latest-raw e)
                      tics (let [d (- (long (:tics raw 0))
                                      (long (:tics prev 0)))]
                             (if (pos? d) d 4))
                      pairs (vec (label-pairs prev raw scenario))
                      dir-ok? (fn [p]
                                (let [d (- (double (:post-bearing-deg p))
                                           (double (:pre-bearing-deg p)))]
                                  (if (= turn :left) (pos? d) (neg? d))))
                      pair (first (sort-by :match-cost
                                           (filter dir-ok? pairs)))]
                  (recur (inc i) raw
                         (conj obs (when pair
                                     (assoc pair
                                            :turn turn :tics tics
                                            :delta-bearing-deg
                                            (- (double (:post-bearing-deg pair))
                                               (double (:pre-bearing-deg pair))))))
                         (conj raws raw)
                         (conj acts act)))
                {:observations obs :raws raws :actions acts :turns turns
                 :scenario scenario}))
            result (assoc result :config config)]
        result)
      (finally (denv/close-env! e)))))

(defn- tracked-label-identities
  [scenario rate raw]
  (let [tr0 (st/make-tracker {:turn-rate rate})
        dets
        (vec (for [l (:labels raw [])
                   :let [info (classify/entity-info (:name l) scenario)
                         cat (:category info)]
                   :when (#{:enemy :health :ammo} cat)
                   :let [bearing-norm (/ (label-bearing-deg
                                          l (double (or (:screen-width scenario) 160)))
                                         half-fov-deg)]]
               {:sig (label-signature l)
                :det {:class cat :bearing bearing-norm
                      :distance (label-distance l scenario)}}))
        tr (st/track-step tr0 {:turn :still :tics 0} (mapv :det dets))
        tr (assoc tr :yaw-deg 0.0) ; detection->allocentric alignment below uses yaw0
        out (into {}
                  (for [{:keys [sig det]} dets]
                    (let [a (st/detection->allocentric tr det)
                          cands (filter #(= (:class det) (:class %)) (:tracks tr))
                          best (first (sort-by (fn [t]
                                                 [(+ (* (- (double (:x t)) (double (:x a)))
                                                       (- (double (:x t)) (double (:x a))))
                                                     (* (- (double (:y t)) (double (:y a)))
                                                        (- (double (:y t)) (double (:y a)))))
                                                  (long (:id t))])
                                              cands))]
                      [sig (when best (:id best))])))]
    out))

(defn- observed-label-identity [scenario rate probe]
  (let [raws (:raws probe)
        frames (mapv #(tracked-label-identities scenario rate %) raws)
        events
        (loop [i 0 last-seen {} events []]
          (if (< i (count frames))
            (let [cur (nth frames i)
                  new-events
                  (for [[sig tid] cur
                        :let [prev (get last-seen sig)
                              prev-i (:i prev)]
                        :when (and prev tid
                                   (> (- i (long prev-i)) 1))]
                    (boolean (= tid (:id prev))))]
              (recur (inc i)
                     (reduce (fn [m [sig tid]]
                               (if tid (assoc m sig {:i i :id tid}) m))
                             last-seen cur)
                     (into events new-events)))
            events))]
    {:n (count events)
     :persisted (count (filter true? events))
     :rate (when (seq events)
             (/ (double (count (filter true? events))) (double (count events))))}))

(defn run-tracker-metrics
  []
  (let [cal-probe (run-turn-probe :health_gathering 1 12)
        cal (turn-rate-validation (:observations cal-probe))
        rate (:turn-rate cal)
        path-probe (run-turn-probe :health_gathering 1 12)
        path (when (:ok cal)
               (path-integration-error-stats rate (:observations path-probe)))
        stress (when (:ok cal) (identity-persistence-stress rate))
        observed (when (:ok cal)
                   (observed-label-identity (:scenario path-probe) rate path-probe))]
    {:calibration cal
     :path-integration path
     :identity {:stress stress :observed observed}
     :off-path-bit-identity (off-path-bit-identity-check)
     :calibration-observations (:observations cal-probe)
     :path-observations (:observations path-probe)}))

;; --- D2 agent A/B + latency --------------------------------------------------

(defn- raw->detections [raw scenario]
  (let [proj (classify/project-state raw scenario)]
    (vec (for [e (:entities proj)
               :when (#{:enemy :health :ammo} (:category e))]
           {:class (:category e)
            :bearing (double (or (:bearing e) 0.0))
            :distance (:distance e)}))))

(defrecord TrackerEnv [base scenario groups tracker-atom arm turn-rate tracker-times p]
  env/Env
  (reset-env [_]
    (reset! tracker-atom
            (st/make-tracker {:turn-rate turn-rate
                              :heading-integration? (not= arm :egocentric)
                              :seed spatial/seed}))
    (env/reset-env base))
  (step-env [_ action]
    (let [res (env/step-env base action)
          amap (actions/actions-map groups action)
          turn (:turn amap :still)
          t0 (System/nanoTime)
          raw @(:latest-raw base)
          dets (raw->detections raw scenario)
          tr (st/track-step @tracker-atom {:turn turn :tics 4} dets)
          _ (reset! tracker-atom tr)
          dt (/ (double (- (System/nanoTime) t0)) 1e6)]
      (when tracker-times (swap! tracker-times conj dt))
      res)))

(defn- extra-for [tracker-atom arm]
  (fn [_ _]
    (if (= arm :shuffled)
      (st/where-bits @tracker-atom {:shuffled-cells? true :seed spatial/seed})
      (st/where-bits @tracker-atom))))

(defn- arm->opts [arm tracker-atom]
  (when-not (= arm :baseline)
    {:extra-fn (extra-for tracker-atom arm)
     :extra-width st/where-width}))

(defn- fire-on-stats [scenario episodes]
  (let [groups (actions/make-groups (:action-groups scenario))
        fire-i (.indexOf ^java.util.List (mapv :id groups) :fire)
        on-i (when (>= fire-i 0)
               (.indexOf ^java.util.List (vec (:values (nth groups fire-i))) :on))]
    (if (or (neg? fire-i) (neg? on-i))
      {:fire-on nil :fire-on-fraction nil}
      (let [fire-count
            (reduce (fn [acc ep]
                      (+ (long acc)
                         (reduce (fn [a [k n]]
                                   (if (and (= (long (first k)) (long fire-i))
                                            (= (long (second k)) (long on-i)))
                                     (+ (long a) (long n))
                                     (long a)))
                                0
                                (:action-counts ep))))
                    0 episodes)
            steps (reduce + 0 (map :steps episodes))]
        {:fire-on fire-count
         :fire-on-fraction (if (pos? steps) (/ (double fire-count) (double steps)) 0.0)}))))

(defn run-ab-run
  "One arm/scenario/seed: 12 episodes agent run with optional tracker env."
  [scenario-id arm seed turn-rate]
  (let [scenario (sc/load-scenario scenario-id)
        tracker-atom (atom nil)
        orig-env denv/sidecar-env
        orig-close denv/close-env!
        agent-opts (merge {:seed seed :episodes episodes
                           :max-steps (:max-steps scenario)
                           :attention? true :tm? true}
                          (arm->opts arm tracker-atom))]
    (with-redefs [denv/sidecar-env
                  (fn [cfg]
                    (let [base (orig-env cfg)]
                      (if (= arm :baseline)
                        base
                        (->TrackerEnv base scenario
                                      (actions/make-groups (:action-groups scenario))
                                      tracker-atom arm turn-rate nil (:p base)))))
                  denv/close-env!
                  (fn [e] (orig-close (if (instance? TrackerEnv e) (:base e) e)))]
      (try
        (let [r (run/run-agent scenario agent-opts)
              eps (:episodes r)
              fire (fire-on-stats scenario eps)]
          {:episodes eps
           :fire-on fire
           :scenario scenario})
        (catch Throwable t
          (throw (ex-info "E4 A/B run failed"
                          {:scenario scenario-id :arm arm :seed seed
                           :cause (.getMessage t)} t)))))))

(def arm-labels
  {:baseline "baseline"
   :allocentric "where-allocentric"
   :egocentric "where-egocentric"
   :shuffled "where-shuffled"})

(defn- bootstrap-paired [a b]
  (let [diffs (mapv - a b)
        n (count diffs)
        g (rng/make-rng 20261217)
        boots (double-array 10000)]
    (dotimes [i 10000]
      (let [s (loop [k 0 acc 0.0]
                (if (< k n)
                  (recur (inc k) (+ acc (double (nth diffs (rng/next-int! g n)))))
                  acc))]
        (aset boots i (/ s (double n)))))
    (java.util.Arrays/sort boots)
    {:mean (mean diffs)
     :lo (quantile boots 0.025)
     :hi (quantile boots 0.975)
     :per-seed diffs :reps 10000 :seed 20261217}))

(defn run-ab
  "Run all arms/scenarios/seeds; returns {:rows :summaries :contrasts :gates}."
  [turn-rate]
  (let [scenario-ids [:defend_the_center :basic :health_gathering]
        arms [:baseline :allocentric :egocentric :shuffled]
        rows
        (vec
         (for [scenario-id scenario-ids
               arm arms
               seed seeds
               :let [r (run-ab-run scenario-id arm seed turn-rate)
                     eps (:episodes r)
                     fire (:fire-on r)]]
           {:scenario scenario-id :arm (get arm-labels arm) :arm-key arm
            :seed seed
            :episodes (mapv (fn [ep]
                              (merge ep
                                     {:seed seed
                                      :arm (get arm-labels arm)
                                      :scenario scenario-id
                                      :episode-reward-raw (:reward ep)}))
                            eps)
            :fire-on fire}))
        arm-stats
        (into {}
              (for [scenario-id scenario-ids
                    arm arms]
                [[scenario-id arm]
                 (let [rs (filter #(and (= scenario-id (:scenario %))
                                        (= arm (:arm-key %))) rows)
                       eps (vec (mapcat :episodes rs))
                       fire-n (reduce + 0 (map #(long (or (get-in % [:fire-on :fire-on]) 0)) rs))
                       steps (reduce + 0 (map :steps eps))]
                   {:arm (get arm-labels arm)
                    :scenario scenario-id
                    :episodes (count eps)
                    :raw-mean (mean (map :reward eps))
                    :reached (count (filter :reached? eps))
                    :mean-steps (mean (map :steps eps))
                    :fire-on fire-n
                    :fire-on-fraction (if (pos? steps) (/ (double fire-n) (double steps)) nil)
                    :per-seed (mapv (fn [s]
                                      (let [es (filter #(= s (:seed %)) eps)]
                                        {:seed s :raw-mean (mean (map :reward es))
                                         :reached (count (filter :reached? es))}))
                                    seeds)})]))
        contrasts
        (vec
         (for [scenario-id scenario-ids
               arm [:allocentric :egocentric :shuffled]
               :let [base (get arm-stats [scenario-id :baseline])
                     cur (get arm-stats [scenario-id arm])
                     cmap (bootstrap-paired (mapv :raw-mean (:per-seed cur))
                                            (mapv :raw-mean (:per-seed base)))
                     reached-delta (- (long (:reached cur)) (long (:reached base)))]]
           {:scenario scenario-id
            :arm (get arm-labels arm)
            :raw-mean-diff (:mean cmap)
            :ci cmap
            :reached-delta reached-delta}))
        get-contrast (fn [scenario-id arm-label]
                       (first (filter #(and (= scenario-id (:scenario %))
                                            (= arm-label (:arm %)))
                                      contrasts)))
        prim-raw-mean-diff (fn [scenario-id]
                             (get-in (first (filter #(and (= scenario-id (:scenario %))
                                                          (= "where-allocentric" (:arm %)))
                                                    contrasts)) [:raw-mean-diff]))
        prim-ci-lo (fn [scenario-id]
                     (get-in (first (filter #(and (= scenario-id (:scenario %))
                                                  (= "where-allocentric" (:arm %)))
                                            contrasts)) [:ci :lo]))
        prim-reached-delta (fn [scenario-id]
                             (:reached-delta (first (filter #(and (= scenario-id (:scenario %))
                                                                  (= "where-allocentric" (:arm %)))
                                                            contrasts))))
        reg-defend (pos? (+ (double (prim-ci-lo :defend_the_center)) 0.3))
        reg-basic (pos? (+ (double (prim-ci-lo :basic)) 15.0))
        reached-defend (>= (long (prim-reached-delta :defend_the_center)) -3)
        reached-basic (>= (long (prim-reached-delta :basic)) -3)
        improve-defend (pos? (double (prim-ci-lo :defend_the_center)))
        improve-basic (pos? (double (prim-ci-lo :basic)))
        gates {:no-regression-defend reg-defend
               :no-regression-basic reg-basic
               :reached-defend reached-defend
               :reached-basic reached-basic
               :improvement-at-least-one (or improve-defend improve-basic)
               :improvement-defend improve-defend
               :improvement-basic improve-basic
               :health-diagnostic-only true}]
    {:rows rows
     :summaries (vec (vals arm-stats))
     :contrasts contrasts
     :gates (assoc gates :all-gates
                   (every? true? [reg-defend reg-basic reached-defend
                                  reached-basic (or improve-defend improve-basic)]))
     :primary-arm "where-allocentric"
     :gated-scenarios ["defend_the_center" "basic"]
     :diagnostic-only ["health_gathering"]}))

(defn measure-tracker-latency [turn-rate steps]
  (let [scenario (sc/load-scenario :defend_the_center)
        tracker-atom (atom nil)
        tracker-times (atom [])
        orig-env denv/sidecar-env
        orig-close denv/close-env!
        extra (extra-for tracker-atom :allocentric)
        result
        (with-redefs [denv/sidecar-env
                      (fn [cfg]
                        (let [base (orig-env cfg)]
                          (->TrackerEnv base scenario
                                        (actions/make-groups (:action-groups scenario))
                                        tracker-atom :allocentric turn-rate tracker-times (:p base))))
                      denv/close-env!
                      (fn [e] (orig-close (if (instance? TrackerEnv e) (:base e) e)))]
          (run/measure-latency scenario
                               {:steps steps :seed 1 :frame-skip 4
                                :agent-opts {:extra-fn extra
                                             :extra-width st/where-width}}))]
    (assoc result
           :tracker-overhead-ms
           {:n (count @tracker-times)
            :median (median @tracker-times)
            :p99 (quantile @tracker-times 0.99)
            :mean (mean @tracker-times)})))

;; --- runner / IO -------------------------------------------------------------

(defn- wjsonl! [path rows]
  (io/make-parents path)
  (spit path (str (str/join "\n" (map json/write-str rows)) "\n")))

(defn- write-edn! [path v]
  (io/make-parents path)
  (spit path (pr-str v)))

(defn run-all
  ([] (run-all "results/spatial-s1"))
  ([out-dir]
   (let [t0 (System/nanoTime)
         metrics (run-tracker-metrics)
         cal (:calibration metrics)
         rate (:turn-rate cal)
         t1 (System/nanoTime)
         ab (when (:ok cal) (run-ab rate))
         t2 (System/nanoTime)
         latency (when (:ok cal) (measure-tracker-latency rate 1200))
         t3 (System/nanoTime)
         summary {:experiment "E4"
                  :metrics metrics
                  :ab (dissoc ab :rows)
                  :latency (dissoc latency :reset-ms)
                  :feature-widths {:baseline 627 :where 827}
                  :off-path-bit-identity (:off-path-bit-identity metrics)
                  :wall-ms {:metrics (/ (double (- t1 t0)) 1e6)
                            :ab (/ (double (- t2 t1)) 1e6)
                            :latency (/ (double (- t3 t2)) 1e6)
                            :total (/ (double (- t3 t0)) 1e6)}}]
     (write-edn! (str out-dir "/e4-metrics.edn") metrics)
     (write-edn! (str out-dir "/e4-summary.edn") summary)
     (when ab
       (wjsonl! (str out-dir "/e4-trials.jsonl")
                (vec (mapcat :episodes (:rows ab)))))
     (when latency
       (write-edn! (str out-dir "/e4-latency.edn") latency))
     (println "E4 calibration" cal)
     (println "E4 path" (:path-integration metrics))
     (println "E4 identity" (:identity metrics))
     (when ab
       (println "E4 gates" (:gates ab))
       (println "E4 contrasts" (vec (map #(select-keys % [:scenario :arm :raw-mean-diff :ci :reached-delta]) (:contrasts ab))))
       (println "E4 summaries" (vec (map #(select-keys % [:scenario :arm :raw-mean :reached :mean-steps :fire-on-fraction]) (:summaries ab)))))
     (when latency
       (println "E4 latency" (select-keys latency [:feature-width :e2e :tracker-overhead-ms])))
     summary)))

(defn -main [& _]
  (run-all)
  (flush)
  (System/exit 0))
