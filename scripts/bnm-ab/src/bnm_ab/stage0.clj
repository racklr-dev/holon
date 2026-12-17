(ns bnm-ab.stage0
  (:require [bnm-ab.metrics :as mt]
            [bnm-ab.lattice-adapter :as la]
            [bnm.model :as bnm]
            [holon.lattice.model :as lat]
            [augur.math :as m]))

(def id "r/solo")
(def structure {:nodes [{:id id :level 0 :parents [] :neighbors [] :children []}]})
(def rates [2.0 5.0 10.0 1.0 0.5 20.0])
(def sims 64)

(defn obs-array [ys]
  (let [a (double-array 6)]
    (dotimes [c 6] (aset a c (double (nth ys c))))
    a))

(defn run []
  (mt/self-test)
  (let [hm (la/create-holon structure {:channels 6})
        bm (bnm/create structure {})
        g (m/rng 42)
        burn 300 eval 200
        result
        (loop [t 0 hm hm bm bm
               recs []]
          (if (< t (+ burn eval))
            (let [arr (obs-array (mapv (fn [c] (m/poisson! g (nth rates c))) (range 6)))
                  y (vec arr)
                  h-points (get (lat/predict-rates hm) id)
                  h-fc (get (lat/forecast hm {:sims sims :seed (+ 1 t) :nodes [id]}) id)
                  b-fc (bnm/forecast bm {:horizon 1 :sims sims :seed (+ 1 t)})
                  _ (assert (= [id] (:ids b-fc)))
                  b-samples (mapv (fn [c]
                                    (let [xs (double-array sims)]
                                      (dotimes [s sims]
                                        (aset xs s (bnm/total b-fc 0 s c)))
                                      xs))
                                  (range 6))
                  hm2 (lat/observe! hm t {id arr})
                  bm2 (bnm/observe! bm t {id arr})
                  b-node (bnm/node bm2 id)
                  b-lam ^doubles (:lam b-node)
                  rec (when (>= t burn)
                        {:t t :y y
                         :h-point (vec h-points)
                         :h-fc-mean (vec (:mean h-fc))
                         :h-p-any (vec (:p-any h-fc))
                         :h-lo (vec (:lo h-fc)) :h-hi (vec (:hi h-fc))
                         :b-point (vec b-lam)
                         :b-fc-mean (mapv mt/sample-mean b-samples)
                         :b-p-any (mapv mt/p-any-samples b-samples)
                         :b-bounds (mapv mt/interval-bounds b-samples)})]
              (recur (inc t) hm2 bm2 (if rec (conj recs rec) recs)))
            recs))
        n-obs (* eval 6)
        mean (fn [xs] (/ (reduce + (map double xs)) (double (count xs))))]
    (println "== Stage 0 sanity: one self-only node, 6 channels, stationary Poisson, burn 300 / eval 200 ==")
    (println "structure:" (pr-str structure))
    (println "holon config:" (pr-str (:config (la/create-holon structure {:channels 6}))))
    (println "bnm config:" (pr-str (:config (bnm/create structure {}))))
    (println "holon forecast sims" sims "bnm forecast sims" sims
             "bnm unit" (bnm/unit (bnm/create structure {}))
             "(bnm :exposure empty => unit 1.0; both models take raw counts)")
    (println "channel | y-mean | holon-point | holon-fc-mean | bnm-point | bnm-fc-mean")
    (doseq [c (range 6)]
      (let [ys (map #(nth (:y %) c) result)
            hp (map #(nth (:h-point %) c) result)
            hf (map #(nth (:h-fc-mean %) c) result)
            bp (map #(nth (:b-point %) c) result)
            bf (map #(nth (:b-fc-mean %) c) result)]
        (println (format "%d | %.3f | %.3f | %.3f | %.3f | %.3f"
                         c (mean ys) (mean hp) (mean hf) (mean bp) (mean bf)))))
    (println "one-step metrics over eval window (all channels):")
    (doseq [[label point-key p-key lo-hi-key]
            [["holon" :h-point :h-p-any :h-fc-bound]
             ["bnm" :b-point :b-p-any :b-bounds]]]
      (let [rows (for [r result
                       c (range 6)
                       :let [y (double (nth (:y r) c))
                             point (double (nth (get r point-key) c))
                             p (double (nth (get r p-key) c))
                             [lo hi] (if (= label "holon")
                                       [(nth (:h-lo r) c) (nth (:h-hi r) c)]
                                       (nth (:b-bounds r) c))]]
                   {:log (mt/poisson-log-score y point)
                    :brier (mt/brier-exceedance p y)
                    :cov (mt/coverage lo hi y)
                    :p p :y y})]
        (println (format "  %-5s log-score %.4f  exceedance-Brier %.4f  cover80 %.3f"
                         label
                         (mean (map :log rows))
                         (mean (map :brier rows))
                         (mean (map :cov rows))))))))

(defn -main [& _] (run))
