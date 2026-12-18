(ns holon.agent.round2-toys-report
  "Toy gate report for Round 2 arms (T1-T8 and T6b with mechanisms on).
  Writes toys.edn and toys.txt under the requested output directory."
  (:require [clojure.java.io :as io]
            [holon.agent.toys :as toys]))

(def r3
  {:advantage-baseline {:window 101}
   :advantage-scale {:rate 0.05 :inner-clip 3.0 :floor 1.0 :clip 5.0}})

(def arms
  [["A0 control" {}]
   ["A1 R3" r3]
   ["A2 C1" {:critic-lambda-from-policy? true}]
   ["A3 C2" {:critic {:visit-kappa 50}}]
   ["A4 C1+R3" (merge r3 {:critic-lambda-from-policy? true})]
   ["A5 channel-norm" {:channel-normalize true}]])

(defn toy-metrics [rob]
  (let [t1 (let [pr (toys/t1-probs (toys/t1-train {:robustness rob}))
                 bests (for [c (range 3)] (nth (get pr c) (mod c 3)))
                 worsts (for [c (range 3)] (nth (get pr c) (mod (inc c) 3)))]
             {:min-best (apply min (map double bests))
              :max-worst (apply max (map double worsts))})
        t2 (let [traced (toys/t2-start-probs (toys/t2-train {:lambda 0.9 :robustness rob}))
                 no-trace (toys/t2-start-probs (toys/t2-train {:lambda 0.0 :robustness rob}))]
             {:traced-p0 (double (nth traced 0))
              :lambda0-p0 (double (nth no-trace 0))})
        t3 (let [ha (toys/t3-train 10.0 0.1 1200 rob)
                 aa (toys/t3-train 0.1 10.0 1200 rob)
                 hp (toys/t3-probs ha)
                 ap (toys/t3-probs aa)]
             {:health-p0 (double (nth hp 0))
              :ammo-p1 (double (nth ap 1))
              :health-probs (mapv double hp)
              :ammo-probs (mapv double ap)})
        t4 (let [{:keys [before after]} (toys/t4-flip {:robustness rob})]
             {:before-p0 (double (nth before 0))
              :after-p1 (double (nth after 1))})
        t5 (let [{:keys [final-uncertainty probs last-reward]}
                (toys/t5-run 700 rob)]
             {:final-uncertainty (double final-uncertainty)
              :p-reduce (double (nth probs 0))
              :p-other (double (nth probs 1))
              :abs-last-reward (Math/abs (double last-reward))})
        t6 (let [off (toys/t6-score (toys/t6-train false 1200 3 rob))
                 on (toys/t6-score (toys/t6-train true 1200 3 rob))]
             {:off-score (double off) :on-score (double on)})
        t6b (let [off (toys/t6b-score (toys/t6b-train false 1200 3 rob))
                  on (toys/t6b-score (toys/t6b-train true 1200 3 rob))]
              {:off-score (double off) :on-score (double on)})
        t7 (let [probs (toys/t7-probs (toys/t7-train {:robustness rob}))]
             {:p-best (double (nth probs 0))
              :p-worst (double (nth probs 1))})
        t8 (let [model (toys/t8-train {:robustness rob})
                 acc (toys/t8-eval model 30)]
             {:accuracy (double acc)})
        pass (fn [{:keys [t1 t2 t3 t4 t5 t6 t6b t7 t8]}]
               {:t1 (and (> (:min-best t1) 0.9)
                         (< (:max-worst t1) 0.1))
                :t2 (and (> (:traced-p0 t2) 0.85)
                         (< (:lambda0-p0 t2) 0.7))
                :t3 (and (> (:health-p0 t3) 0.9)
                         (> (:ammo-p1 t3) 0.9))
                :t4 (and (> (:before-p0 t4) 0.9)
                         (> (:after-p1 t4) 0.9))
                :t5 (and (< (:final-uncertainty t5) 1e-9)
                         (> (:p-reduce t5) 0.9)
                         (< (:p-other t5) 0.1)
                         (< (:abs-last-reward t5) 0.05))
                :t6 (and (>= (:on-score t6) 0.9)
                         (>= (:on-score t6) (:off-score t6)))
                :t6b (and (>= (:on-score t6b) 0.9)
                          (>= (:on-score t6b) (:off-score t6b)))
                :t7 (and (> (:p-best t7) 0.9)
                         (< (:p-worst t7) 0.1))
                :t8 (> (:accuracy t8) 0.85)})]
    (let [m {:t1 t1 :t2 t2 :t3 t3 :t4 t4 :t5 t5 :t6 t6 :t6b t6b :t7 t7 :t8 t8}
          p (pass m)]
      (assoc m :pass p :all-pass? (every? true? (vals p))))))

(defn report
  ([out-dir] (report out-dir arms))
  ([out-dir arm-list]
   (io/make-parents (str out-dir "/toys.txt"))
   (let [results (vec (for [[label rob] arm-list]
                        {:label label :robustness rob :metrics (toy-metrics rob)}))
         edn (pr-str results)
         lines (with-out-str
                 (doseq [{:keys [label metrics]} results
                         :let [t1 (:t1 metrics) t2 (:t2 metrics)
                               t3 (:t3 metrics) t4 (:t4 metrics)
                               t5 (:t5 metrics) t6 (:t6 metrics)
                               t6b (:t6b metrics) t7 (:t7 metrics)
                               t8 (:t8 metrics) p (:pass metrics)]]
                   (println (str "ARM " label))
                   (println (format " T1 min-best %.4f max-worst %.4f pass=%s"
                                    (double (:min-best t1)) (double (:max-worst t1))
                                    (:t1 p)))
                   (println (format " T2 traced-P0 %.4f lambda0-P0 %.4f pass=%s"
                                    (double (:traced-p0 t2)) (double (:lambda0-p0 t2))
                                    (:t2 p)))
                   (println (format " T3 health-P0 %.4f ammo-P1 %.4f pass=%s health-probs=%s ammo-probs=%s"
                                    (double (:health-p0 t3)) (double (:ammo-p1 t3))
                                    (:t3 p)
                                    (pr-str (mapv #(/ (Math/round (* 10000.0 (double %))) 10000.0)
                                                  (:health-probs t3)))
                                    (pr-str (mapv #(/ (Math/round (* 10000.0 (double %))) 10000.0)
                                                  (:ammo-probs t3)))))
                   (println (format " T4 before-P0 %.4f after-P1 %.4f pass=%s"
                                    (double (:before-p0 t4)) (double (:after-p1 t4))
                                    (:t4 p)))
                   (println (format " T5 final-unc %.4f P-reduce %.4f P-other %.4f abs-last-reward %.4f pass=%s"
                                    (double (:final-uncertainty t5))
                                    (double (:p-reduce t5))
                                    (double (:p-other t5))
                                    (double (:abs-last-reward t5))
                                    (:t5 p)))
                   (println (format " T6 off-score %.4f on-score %.4f pass=%s"
                                    (double (:off-score t6)) (double (:on-score t6))
                                    (:t6 p)))
                   (println (format " T6b off-score %.4f on-score %.4f pass=%s"
                                    (double (:off-score t6b)) (double (:on-score t6b))
                                    (:t6b p)))
                   (println (format " T7 P-best %.4f P-worst %.4f pass=%s"
                                    (double (:p-best t7)) (double (:p-worst t7))
                                    (:t7 p)))
                   (println (format " T8 accuracy %.4f pass=%s"
                                    (double (:accuracy t8)) (:t8 p)))
                   (println (str " ALL-PASS " (:all-pass? metrics)))
                   (println)))]
     (spit (str out-dir "/toys.edn") edn)
     (spit (str out-dir "/toys.txt") lines)
     (print lines)
     (flush)
     {:results results :lines lines})))

(defn -main [& args]
  (let [out-dir (or (first args)
                    (System/getenv "DOOM_ROUND2_OUT")
                    "results/diagnostic-reward-robustness/round2")]
    (report out-dir)
    (System/exit 0)))
