(ns holon.controller-test
  (:require [clojure.set :as set]
            [clojure.test :refer [deftest is testing]]
            [holon.controller :as ctl]
            [holon.rng :as rng]
            [holon.sdr :as sdr]))

(deftest selection-uses-relevance-uncertainty-and-cost
  (let [r (rng/make-rng 5)
        ctx (sdr/sdr (rng/sample-indices r 128 12))
        match (sdr/sdr (rng/sample-indices r 128 12))
        unrelated (vec (set/difference (set (range 64 128)) (set ctx)))
        ;; make one candidate's code exactly the context, another disjoint from it
        candidates [{:id 1 :weight 1.0 :uncertainty 0.0 :code ctx}
                    {:id 2 :weight 1.0 :uncertainty 0.0 :code (sdr/sdr unrelated)}
                    {:id 3 :weight 0.1 :uncertainty 0.8 :cost 0.0}
                    {:id 4 :weight 1.0 :uncertainty 0.9 :cost 1.0}
                    {:id 5 :weight 1.0 :available? false}]
        c (ctl/make-controller {:max-experts 2 :uncertainty-weight 0.5 :cost-weight 0.5})
        res (ctl/select-experts c candidates ctx)]
    (is (= 2 (count (:selected res))))
    (is (= 1 (first (:selected res))) "the expert whose code matches the context ranks first")
    (is (not (contains? (set (:selected res)) 2)) "unrelated expert is skipped under the budget")
    (is (not (contains? (set (:selected res)) 5)) "unavailable experts are never selected")
    (let [utils (:utilities res)]
      (is (> (get utils 1) (get utils 2)))
      (is (> (get utils 1) (get utils 4))))))

(deftest sweeps-scale-with-uncertainty
  (let [c (ctl/make-controller {:max-sweeps 4 :sweep-threshold 0.4})]
    (is (= 1 (ctl/allocate-sweeps c 0.0)))
    (is (= 1 (ctl/allocate-sweeps c 0.2)))
    (is (= 1 (ctl/allocate-sweeps c 0.4)))
    (is (= 2 (ctl/allocate-sweeps c 0.4001)) "crossing the threshold grants a sweep immediately")
    (is (= 2 (ctl/allocate-sweeps c 0.5)))
    (is (= 2 (ctl/allocate-sweeps c 0.6)) "end of the first band stays at 2")
    (is (= 3 (ctl/allocate-sweeps c 0.6001)))
    (is (= 3 (ctl/allocate-sweeps c 0.7)))
    (is (= 3 (ctl/allocate-sweeps c 0.8)) "end of the second band stays at 3")
    (is (= 4 (ctl/allocate-sweeps c 0.8001)))
    (is (= 4 (ctl/allocate-sweeps c 1.0)))
    (is (<= (ctl/allocate-sweeps c 0.6) (ctl/allocate-sweeps c 0.9)))))

(deftest sweeps-rescale-threshold-bands
  (testing "max-sweeps 4 threshold 0.4 bands are (0.4,0.6] (0.6,0.8] (0.8,1]"
    (let [c (ctl/make-controller {:max-sweeps 4 :sweep-threshold 0.4})]
      (is (= 1 (ctl/allocate-sweeps c 0.4)) "at threshold is 1 sweep")
      (is (= 2 (ctl/allocate-sweeps c 0.400001))
          "just above threshold is the first rescaled band")
      (is (= 2 (ctl/allocate-sweeps c 0.55)))
      (is (= 2 (ctl/allocate-sweeps c 0.6)))
      (is (= 3 (ctl/allocate-sweeps c 0.600001)))
      (is (= 3 (ctl/allocate-sweeps c 0.7)))
      (is (= 3 (ctl/allocate-sweeps c 0.8)))
      (is (= 4 (ctl/allocate-sweeps c 0.800001)))
      (is (= 4 (ctl/allocate-sweeps c 0.9)))
      (is (= 4 (ctl/allocate-sweeps c 1.0)) "u=1 reaches max-sweeps")
      (is (= 4 (ctl/allocate-sweeps c 1.5)) "above 1 clamps to max-sweeps")))
  (testing "default max-sweeps 3 threshold 0.35 bands are (0.35,0.675] and (0.675,1]"
    (let [c (ctl/make-controller)]
      (is (= 1 (ctl/allocate-sweeps c 0.35)))
      (is (= 2 (ctl/allocate-sweeps c 0.350001)))
      (is (= 2 (ctl/allocate-sweeps c 0.5)))
      (is (= 2 (ctl/allocate-sweeps c 0.675)))
      (is (= 3 (ctl/allocate-sweeps c 0.675001)))
      (is (= 3 (ctl/allocate-sweeps c 1.0)))))
  (testing "max-sweeps 2 reaches 2 for every uncertainty above threshold"
    (let [c (ctl/make-controller {:max-sweeps 2 :sweep-threshold 0.4})]
      (is (= 1 (ctl/allocate-sweeps c 0.0)))
      (is (= 1 (ctl/allocate-sweeps c 0.4)))
      (is (= 2 (ctl/allocate-sweeps c 0.400001)))
      (is (= 2 (ctl/allocate-sweeps c 0.7)))
      (is (= 2 (ctl/allocate-sweeps c 0.999)))
      (is (= 2 (ctl/allocate-sweeps c 1.0)))
      (is (= 2 (ctl/allocate-sweeps c 1.5)))))
  (testing "threshold 0 uses the full range over (0,1]"
    (let [c (ctl/make-controller {:max-sweeps 3 :sweep-threshold 0.0})]
      (is (= 1 (ctl/allocate-sweeps c 0.0)))
      (is (= 2 (ctl/allocate-sweeps c 0.0001)))
      (is (= 2 (ctl/allocate-sweeps c 0.5)))
      (is (= 3 (ctl/allocate-sweeps c 0.5001)))
      (is (= 3 (ctl/allocate-sweeps c 1.0)))))
  (testing "threshold 1 never exceeds 1 sweep"
    (let [c (ctl/make-controller {:max-sweeps 3 :sweep-threshold 1.0})]
      (is (= 1 (ctl/allocate-sweeps c 0.0)))
      (is (= 1 (ctl/allocate-sweeps c 0.5)))
      (is (= 1 (ctl/allocate-sweeps c 1.0)))
      (is (= 1 (ctl/allocate-sweeps c 2.0)))))
  (testing "max-sweeps 1 always returns 1"
    (let [c (ctl/make-controller {:max-sweeps 1 :sweep-threshold 0.1})]
      (is (= 1 (ctl/allocate-sweeps c 1.0))))))

(deftest growth-triggers-only-on-persistent-surprise-and-budget
  (let [c (ctl/make-controller {:surprise-threshold 0.7 :growth-streak 3 :growth-budget 2})
        c1 (ctl/note-surprise! c 0.9)
        c2 (ctl/note-surprise! c1 0.8)
        c3 (ctl/note-surprise! c2 0.2)]
    (testing "a low-surprise step resets the streak"
      (is (= 0 (:surprise-streak c3)))
      (is (not (ctl/should-grow? c3))))
    (testing "three consecutive surprises trigger growth"
      (let [s1 (ctl/note-surprise! c 0.9)
            s2 (ctl/note-surprise! s1 0.85)
            s3 (ctl/note-surprise! s2 0.95)]
        (is (not (ctl/should-grow? s1)))
        (is (not (ctl/should-grow? s2)))
        (is (ctl/should-grow? s3))
        (let [g1 (ctl/grow! s3)]
          (is (= 1 (:growths g1)))
          (is (= 0 (:surprise-streak g1)))
          (is (not (ctl/should-grow? g1)))
          ;; after another streak, one more growth is allowed, then budget is exhausted
          (let [t1 (-> g1 (ctl/note-surprise! 0.9) (ctl/note-surprise! 0.9) (ctl/note-surprise! 0.9))
                g2 (ctl/grow! t1)]
            (is (= 2 (:growths g2)))
            (let [t2 (-> g2 (ctl/note-surprise! 0.9) (ctl/note-surprise! 0.9) (ctl/note-surprise! 0.9))]
              (is (not (ctl/should-grow? t2))))))))))

(deftest uncertainty-has-positive-sign-and-cost-penalizes
  (let [c (ctl/make-controller {:max-experts 1 :uncertainty-weight 0.5 :cost-weight 0.5})
        uncertain {:id 1 :weight 0.5 :uncertainty 0.9 :cost 0.0}
        certain {:id 2 :weight 0.8 :uncertainty 0.0 :cost 0.0}
        expensive {:id 3 :weight 1.2 :uncertainty 0.0 :cost 1.0}
        sel-u (ctl/select-experts c [uncertain certain] nil)
        sel-c (ctl/select-experts c [certain expensive] nil)]
    (is (= [1] (:selected sel-u))
        "higher uncertainty raises utility (utility = weight + 0.5*uncertainty)")
    (is (= [2] (:selected sel-c))
        "higher cost lowers utility (utility = weight - 0.5*cost)")))

(deftest grow-does-not-exceed-budget
  (let [c (ctl/make-controller {:growth-budget 1 :growth-streak 1})
        g1 (ctl/grow! (ctl/note-surprise! c 0.9))
        g2 (ctl/grow! (ctl/note-surprise! g1 0.9))]
    (is (= 1 (:growths g1)))
    (is (= 1 (:growths g2)) "grow! is a no-op once budget is used")))
