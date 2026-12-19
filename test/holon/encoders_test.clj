(ns holon.encoders-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.encoders :as enc]
            [holon.sdr :as sdr]))

(deftest scalar-encoder-properties
  (let [e (enc/scalar-encoder {:min 0.0 :max 100.0 :w 21 :buckets 22})
        code (fn [v] ((:encode e) v))]
    (testing "fixed sparsity and width"
      (is (= 21 (:w e)))
      (is (= 42 (:n e)))
      (is (= 21 (sdr/size (code 0.0))))
      (is (= 21 (sdr/size (code 57.3)))))
    (testing "same value same code; endpoints differ maximally"
      (is (= (sdr/bits (code 50.0)) (sdr/bits (code 50.0))))
      (is (= 0 (sdr/overlap (code 0.0) (code 100.0))))
      (is (= 20 (sdr/overlap (code 0.0) (code 5.0))))
      (is (= 21 (sdr/overlap (code 0.0) (code 0.0)))))
    (testing "overlap decreases with distance"
      (let [c (code 47.6)
            ov (fn [v] (sdr/overlap c (code v)))]
        (is (>= (ov 48.0) (ov 60.0) 0))
        (is (>= (ov 60.0) (ov 90.0)))))
    (testing "values clamp to [min, max]"
      (is (= (sdr/bits (code 0.0)) (sdr/bits (code -10.0))))
      (is (= (sdr/bits (code 100.0)) (sdr/bits (code 999.0)))))
    (testing "decode returns a range covering the value"
      (doseq [v [0.0 12.0 50.0 77.7 100.0]]
        (let [[lo hi] ((:decode e) (code v))]
          (is (<= (- lo 1e-6) v (+ hi 1e-6))))))))

(deftest date-time-encoder-properties
  (let [e (enc/date-time-encoder {})
        code (fn [dow minutes] ((:encode e) [dow minutes]))
        monday (code 0 600)
        tuesday (code 1 600)
        monday-far (code 0 1400)
        saturday (code 5 600)
        sunday (code 6 600)]
    (testing "sparsity: weekday 40 + time 21, plus 16 on weekends"
      (is (= 61 (sdr/size monday)))
      (is (= 77 (sdr/size saturday))))
    (testing "same time on different weekdays shares only the time block"
      (is (= 21 (sdr/overlap monday tuesday)))
      (is (= 40 (sdr/overlap monday monday-far)))
      (is (= 0 (sdr/overlap monday (code 1 1439))))
      (is (= 37 (sdr/overlap saturday sunday))))
    (testing "same weekday, closer times overlap more"
      (let [a (code 2 300)
            b (code 2 310)
            c (code 2 1200)]
        (is (> (sdr/overlap a b) (sdr/overlap a c)))
        (is (>= (sdr/overlap a c) 0))))
    (testing "all bits are in range"
      (is (every? #(<= % (:n e)) (sdr/bits (code 6 1439)))))))


(deftest scalar-encoder-decode-edge-cases
  (let [e (enc/scalar-encoder {:min 0.0 :max 100.0 :w 5 :buckets 10})
        union (long-array (distinct (sort (concat (vec ((:encode e) 20.0))
                                                    (vec ((:encode e) 80.0))))))
        [ulo uhi] ((:decode e) union)]
    (is (<= ulo 20.0))
    (is (>= uhi 80.0)))
  (let [e (enc/scalar-encoder {:min 0.0 :max 100.0 :w 21 :buckets 22})
        [lo hi] ((:decode e) (long-array [10 11 12]))]
    (is (<= lo hi)))
  (let [e (enc/scalar-encoder {:min 0.0 :max 10.0 :w 5 :buckets 1})
        [lo hi] ((:decode e) ((:encode e) 5.0))]
    (is (not (Double/isNaN (double lo))))
    (is (not (Double/isInfinite (double lo))))
    (is (<= lo hi))))
