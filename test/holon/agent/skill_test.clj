(ns holon.agent.skill-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.skill :as s]
            [holon.rng :as rng]))

(defn- obs-seq [m rows]
  (reduce (fn [sk [cues a sig]] (s/observe! sk cues a sig)) m rows))

(deftest complete-windows-and-recommend
  (let [m0 (s/make-skill 2 2 {:horizon 1})
        m1 (s/observe! m0 [0] 0 0.0)
        m2 (s/observe! m1 [0] 1 1.0)
        h2 (s/make-skill 2 2 {:horizon 2})
        partial (s/observe! h2 [1] 0 1.0)]
    (is (empty? (:pending m2)))
    (is (= [1 1 0 0] (vec (:counts m2))))
    (is (= 1 (s/recommend m2 [0])))
    (is (= [0.5 0.5] (s/probabilities m2 [] 0.0)))
    (is (= [0.1 0.9] (s/probabilities m2 [0] 0.2)))
    (is (seq (:pending partial)))
    (is (empty? (:pending (s/end-episode! partial))) "end-episode drops incomplete windows")
    (is (vector? (:counts m2)) "persistent EDN-safe table")
    (is (= (s/make-skill 2 2 {}) (edn/read-string (pr-str (s/make-skill 2 2 {})))))))

(deftest signed-lag-calibration-and-forgetting
  (let [m0 (s/make-skill 1 2 {:mode :lags :horizon 4 :minimum 2})
        ep (fn [m a]
             (let [m (s/observe! m [0] a 0.0)
                   m (reduce (fn [x _] (s/observe! x [] 0 0)) m (range 2))
                   m (s/observe! m [] 0 (if (zero? a) -1.0 1.0))]
               (s/end-episode! m)))
        trained (-> m0 (ep 0) (ep 1) (ep 0) (ep 1))
        fixed (s/calibrate trained)]
    (is (= 3 (:delay fixed)))
    (is (= [-1.0 1.0] (:scores (s/predict fixed [0]))))
    (is (= 1 (s/recommend fixed [0])))
    (is (= (vec (repeat 8 2)) (vec (:counts fixed))))
    (testing "memory 1 forgets older outcomes"
      (let [m (s/make-skill 1 2 {:mode :lags :memory 1 :horizon 2})
            m (-> m (s/observe! [0] 0 0) (s/end-episode!)
                  (s/observe! [0] 1 1) (s/end-episode!))
            fixed (s/calibrate m)
            m2 (s/observe! fixed [0] 1 -1)]
        (is (= 0 (:delay fixed)))
        (is (= 0 (s/recommend m2 [0])))))))

(deftest priority-reweighting-no-retraining
  (let [health (s/make-skill 1 2 {:horizon 1})
        ammo (s/make-skill 1 2 {:horizon 1})
        health (obs-seq health [[[0] 0 1] [[0] 1 0]])
        ammo (obs-seq ammo [[[0] 0 0] [[0] 1 1]])]
    (is (= [0.5 0.5] (s/arbitrate [[health 1] [ammo 1]] [0] 0)))
    (is (= [1.0 0.0] (s/arbitrate [[health 10.0] [ammo 0.1]] [0] 0)))
    (is (= [0.0 1.0] (s/arbitrate [[health 0.1] [ammo 10.0]] [0] 0)))
    (is (= [1.0 0.0] (s/arbitrate [[health 10.0] [ammo 0.1]] [0] 0)))))

(deftest unseen-fallback-sampling-and-snapshot
  (let [m0 (s/make-skill 2 3 {:mode :lags :horizon 1})
        trained (obs-seq m0 [[[0] 0 0.0] [[0] 1 0.0] [[0] 2 1.0]])]
    (is (nil? (s/predict m0 [0])))
    (is (nil? (s/recommend m0 [1])))
    (is (every? #(< (Math/abs (- (/ 1.0 3.0) (double %))) 1e-12)
                (s/probabilities m0 [] 0.5)))
    (let [r1 (rng/make-rng 42) r2 (rng/make-rng 42)]
      (is (= (repeatedly 10 #(s/sample [0.2 0.3 0.5] r1))
             (repeatedly 10 #(s/sample [0.2 0.3 0.5] r2)))))
    (let [fixed (s/calibrate trained)
          snap (s/snapshot fixed)
          roundtrip (edn/read-string (pr-str snap))
          restored (s/restore roundtrip)]
      (is (= snap (s/snapshot restored)))
      (is (vector? (:counts restored)))
      (is (= (s/snapshot (s/observe! (s/restore roundtrip) [0] 1 -1.0))
             (s/snapshot (s/observe! fixed [0] 1 -1.0))))
      (is (= m0 (edn/read-string (pr-str m0))))))
  (let [m (s/make-skill 1 2 {})]
    (doseq [f [#(s/make-skill 1 2 {:horizon 0})
               #(s/make-skill 1 2 {:prior ##Inf})
               #(s/make-skill 1 2 {:delay 2})
               #(s/probabilities m [] ##NaN)
               #(s/observe! m [1] 0 0)
               #(s/observe! m [] 2 0)
               #(s/observe! m [] 0 ##NaN)
               #(s/calibrate m)
               #(s/probabilities m [0] 1.1)
               #(s/arbitrate [] [0] 0)
               #(s/arbitrate [[m -1]] [0] 0)
               #(s/restore {:schema-version 99})]]
      (is (thrown? Exception (f))))))


(deftest event-mode-end-episode-flushes-terminal-windows
  (let [m0 (s/make-skill 2 2 {:mode :event :horizon 3})
        ;; horizon 3: t1,t2 pending; t3 records t1 window; t4 terminal signal
        m1 (s/observe! m0 [0] 0 0.0)
        m2 (s/observe! m1 [1] 1 0.0)
        m3 (s/observe! m2 [0] 0 0.0)
        m4 (s/observe! m3 [1] 1 0.0)
        m5 (s/observe! m4 [1] 1 1.0)
        flushed (s/end-episode! m5)
        row-count (fn [m bit act]
                    (long (nth (:counts m)
                               (+ (* (+ (* bit 2) act) 1) 0))))]
    (is (= 2 (count (:pending m5))) "horizon-1 pending steps remain before end")
    (is (= 1 (row-count m5 1 1)) "terminal observe itself is recorded in order")
    (is (empty? (:pending flushed)))
    (is (= (+ (row-count m5 1 1) 2) (row-count flushed 1 1))
        "both pending suffix windows are flushed with terminal signal")
    (is (= (row-count m5 0 0) (row-count flushed 0 0)))
    (let [h1 (s/make-skill 2 2 {:mode :event :horizon 1})
          h1o (s/observe! h1 [0] 1 1.0)
          h1e (s/end-episode! h1o)]
      (is (= h1o h1e) "horizon 1 records immediately and end is a no-op"))
    (let [lg (s/make-skill 2 2 {:mode :lags :horizon 3})
          lo (-> lg (s/observe! [0] 0 1.0) (s/observe! [1] 1 0.0))
          le (s/end-episode! lo)]
      (is (= (:counts lo) (:counts le))
          "lags mode does not fabricate future outcomes at episode end")
      (is (empty? (:pending le))))
    (let [snap (s/snapshot m5)
          restored (s/restore (edn/read-string (pr-str snap)))]
      (is (= snap (s/snapshot restored)))
      (is (= (s/snapshot flushed) (s/snapshot (s/end-episode! restored)))))))
