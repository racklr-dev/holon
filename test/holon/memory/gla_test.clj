(ns holon.memory.gla-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.bench.baselines :as base]
            [holon.memory.gla :as gla]))

(defn- check-gradient [model tokens]
  (let [fwd (gla/forward model tokens)
        grads (gla/backward model fwd)
        eps 1e-5
        loss (fn []
               (let [f (gla/forward model tokens)]
                 (/ (double (:loss f)) (double (max 1 (long (:n-pred f)))))))]
    (doseq [k (keys (:params model))]
      (let [^doubles p (get (:params model) k)
            ^doubles gr (get grads k)
            n (alength p)]
        (dotimes [i n]
          (let [orig (aget p i)]
            (aset p i (+ orig eps))
            (let [lp (loss)]
              (aset p i (- orig eps))
              (let [lm (loss)
                    num (/ (- lp lm) (* 2.0 eps))
                    ana (aget gr i)
                    ok (< (Math/abs (- num ana)) (+ 2e-5 (* 2e-3 (Math/abs ana))))]
                (when-not ok
                  (is false (str "gradient mismatch " k "[" i "]: analytic " ana " numeric " num)))
                (aset p i orig)))))))))

(deftest gradients-match-finite-differences
  (let [model (gla/init-model {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :seed 3})
        tokens [1 2 0 4]]
    (check-gradient model tokens)
    (is true)))

(deftest training-beats-bigram-on-context-dependent-sequences
  (let [seqs [[0 1 2 3 4 5 0 1 2 3 4 5]
              [0 1 2 4 5 3 0 1 2 4 5 3]
              [5 4 3 2 1 0 5 4 3 2 1 0]]
        model (gla/init-model {:vocab 6 :d-in 8 :d-k 6 :d-v 4 :seed 5})
        initial (gla/evaluate model seqs)
        opts {:lr 0.05}
        model (reduce (fn [m _]
                        (reduce (fn [m s] (:model (gla/train-step! m s opts))) m seqs))
                      model (range 300))
        final (gla/evaluate model seqs)
        bm (base/bigram-evaluate (base/bigram-fit seqs 6) seqs)]
    (is (< (:loss final) (* 0.25 (:loss initial)))
        (str "initial loss " (:loss initial) " final " (:loss final)))
    (is (> (:accuracy final) 0.95)
        (str "accuracy " (:accuracy final)))
    (testing "beats a matched online bigram baseline on the same sequences"
      (is (< (:loss final) (:loss bm))
          (str "gla " (:loss final) " bigram " (:loss bm)))
      (is (> (:accuracy final) (:accuracy bm))
          (str "gla acc " (:accuracy final) " bigram " (:accuracy bm))))))

(deftest spiking-readout-approximates-dense-gla-output
  (let [seqs [[0 1 2 3 4 5 0 1 2 3 4 5] [0 1 2 4 5 3 0 1 2 4 5 3]]
        model (reduce (fn [m _]
                        (reduce (fn [m s] (:model (gla/train-step! m s {:lr 0.05}))) m seqs))
                      (gla/init-model {:vocab 6 :d-in 8 :d-k 6 :d-v 4 :seed 5}) (range 100))
        f (gla/forward model (first seqs))
        o ^doubles (:o (peek (:cache f)))
        sr (gla/spiking-readout model o)]
    (is (< (:relative-error sr) 0.15) (str "relative error " (:relative-error sr)))
    (is (> (:sparsity sr) 0.3) (str "sparsity " (:sparsity sr)))
    (is (= 6 (alength ^doubles (:logits sr))))))

(deftest score-stream-matches-evaluate-on-one-passage
  (let [model (gla/init-model {:vocab 6 :d-in 8 :d-k 6 :d-v 4 :seed 5})
        passage [0 1 2 3 4 5 0 1 2 3 4 5 0 1 2 3 4 5]]
    (is (= (:loss (gla/score-stream model passage))
           (:loss (gla/evaluate model [passage]))))
    (is (< (:loss (gla/score-stream model passage)) 2.0))))
