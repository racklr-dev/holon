(require '[holon.lattice.model :as lat]
         '[augur.math :as m])

(def base {:channels 1
           :decays [0.5 0.93]
           :forget 0.98
           :level-discount 0.95
           :prior-weight 0.02
           :max-branching 0.95})

(defn- obs1 [^double v]
  (let [a (double-array 1)] (aset a 0 v) a))

(defn- mean [xs] (/ (reduce + (map double xs)) (double (count xs))))

(defn- shift-run [seed cusum? pre post rate0 rate1]
  (let [g (m/rng (+ 1000 seed))
        m0 (lat/create {:nodes [{:id "dst" :level 0}]}
                       (merge base {:cusum-enabled cusum?}))]
    (loop [t 0 md m0 post-err 0.0 recover nil alarms 0 active 0]
      (if (< t (+ pre post))
        (let [rate (if (< t pre) rate0 rate1)
              arr (obs1 (double (m/poisson! g rate)))
              pred (aget ^doubles (get (lat/predict-rates md) "dst") 0)
              md2 (lat/observe! md t {"dst" arr})
              flag (lat/regime-flag md2 "dst" 0)
              st (lat/regime-strength md2 "dst" 0)
              recover (if (and (nil? recover) (>= t pre)
                               (> pred (* 0.5 rate1))
                               (< (Math/abs (- pred rate1)) (* 0.25 rate1)))
                        (- t pre) recover)]
          (recur (inc t) md2
                 (if (>= t pre)
                   (+ post-err (* (- pred (aget arr 0)) (- pred (aget arr 0))))
                   post-err)
                 recover
                 (if (= t flag) (inc alarms) alarms)
                 (if (pos? st) (inc active) active)))
        {:post post-err :recover (or recover post) :alarms alarms
         :active active :strength (lat/regime-strength md "dst" 0)}))))

(defn- stationary-run [seed rate n cusum?]
  (let [g (m/rng (+ 3000 seed))
        m0 (lat/create {:nodes [{:id "dst" :level 0}]}
                       (merge base {:cusum-enabled cusum?}))]
    (loop [t 0 md m0 pe 0.0 alarms 0 active 0 max-run 0 run 0]
      (if (< t n)
        (let [arr (obs1 (double (m/poisson! g rate)))
              pred (aget ^doubles (get (lat/predict-rates md) "dst") 0)
              md2 (lat/observe! md t {"dst" arr})
              st (lat/regime-strength md2 "dst" 0)
              on? (pos? st)
              run (if on? (inc run) 0)]
          (recur (inc t) md2
                 (+ pe (* (- pred (aget arr 0)) (- pred (aget arr 0))))
                 (if (= t (lat/regime-flag md2 "dst" 0)) (inc alarms) alarms)
                 (if on? (inc active) active)
                 (max max-run run) run))
        {:pe pe :alarms alarms :active active :max-run max-run}))))

(let [seeds (range 1 16)]
  (println "== Poisson shift 1 -> 5 (pre 500, post 300, seeds 1-15) ==")
  (let [fixed (mapv #(shift-run % false 500 300 1.0 5.0) seeds)
        cus (mapv #(shift-run % true 500 300 1.0 5.0) seeds)]
    (doseq [[label rs] [["fixed" fixed] ["cusum" cus]]]
      (println (format "%-5s recovery %.2f post-sq-error %.1f alarms %.2f active %.2f"
                       label
                       (mean (map :recover rs))
                       (mean (map :post rs))
                       (mean (map :alarms rs))
                       (mean (map :active rs)))))
    (println "faster-every-seed"
             (every? true? (mapv (fn [a b] (< (long (:recover b)) (long (:recover a))))
                                 fixed cus))
             "fewer-post-error"
             (count (filter true? (mapv (fn [a b] (< (double (:post b)) (double (:post a))))
                                        fixed cus)))
             "of" (count seeds)))
  (println "== stationary Poisson (2000 bins, seeds 1-15) ==")
  (doseq [rate [1.0 2.0 5.0 10.0]]
    (let [fixed (mapv #(stationary-run % rate 2000 false) seeds)
          cus (mapv #(stationary-run % rate 2000 true) seeds)]
      (println (format "rate %.1f fixed-pe %.1f cusum-pe %.1f alarms %d active %d max-run %d"
                       rate
                       (mean (map :pe fixed))
                       (mean (map :pe cus))
                       (reduce + (map :alarms cus))
                       (reduce + (map :active cus))
                       (reduce max (map :max-run cus)))))))
