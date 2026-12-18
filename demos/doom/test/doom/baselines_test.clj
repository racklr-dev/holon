(ns doom.baselines-test
  (:require [clojure.test :refer [deftest is testing]]
            [doom.baselines :as lq]))

(defn- make-test-lq
  ([n] (make-test-lq n {}))
  ([n opts]
   (lq/make-linear-q [{:id :act :actions 2}] nil n
                     (merge {:eta 1.0 :lambda 1.0 :gamma 1.0
                             :epsilon 0.0 :epsilon-min 0.0 :epsilon-decay 1.0}
                            opts))))

(defn- weights ^doubles [lq]
  (:w (first (:groups lq))))

(defn- traces ^doubles [lq]
  (:tr (first (:groups lq))))

(defn- approx? [a b]
  (< (Math/abs (- (double a) (double b))) 1e-9))

(deftest linear-q-full-trace-update-delayed-feature
  (let [lq0 (make-test-lq 2)
        lq1 (lq/linear-q-update lq0 (long-array [0]) [0] 1.0 (long-array [1]) false)
        lq2 (lq/linear-q-update lq1 (long-array [1]) [0] 1.0 (long-array []) true)
        w (weights lq2)]
    ;; action 0 offset 0: feature 0 carries trace through both steps (2),
    ;; current feature 1 enters at step 2 (1).
    (is (approx? (aget w 0) 2.0))
    (is (approx? (aget w 1) 1.0))))

(deftest linear-q-full-trace-update-multi-action
  (let [lq0 (make-test-lq 2)
        lq1 (lq/linear-q-update lq0 (long-array [0]) [0] 0.0 (long-array [1]) false)
        lq2 (lq/linear-q-update lq1 (long-array [1]) [1] 1.0 (long-array []) true)
        w (weights lq2)]
    ;; traces from step 1 (action 0, feature 0) must update on the step 2
    ;; reward even though action 1 / feature 1 was current.
    (is (approx? (aget w 0) 1.0))
    (is (approx? (aget w 3) 1.0))
    (is (approx? (aget w 1) 0.0))
    (is (approx? (aget w 2) 0.0))))

(deftest linear-q-terminal-step-does-not-bootstrap
  (let [lq0 (make-test-lq 2)
        w0 (weights lq0)
        _ (aset w0 1 10.0) ; action 0, feature 1 has value 10
        lq1 (lq/linear-q-update lq0 (long-array [0]) [0] 0.0 (long-array [1]) true)
        w (weights lq1)]
    (is (approx? (aget w 0) 0.0)
        "done? ignores next-state value (otherwise delta 10 updates feature 0")
    (is (approx? (aget w 1) 10.0))))

(deftest linear-q-reset-traces-clears-between-episodes
  (let [lq0 (make-test-lq 2)
        lq1 (lq/linear-q-update lq0 (long-array [0]) [0] 1.0 (long-array [1]) false)
        w-before (vec (weights lq1))
        lq2 (lq/linear-q-reset-traces! lq1)]
    (is (every? zero? (vec (traces lq2))))
    (is (= w-before (vec (weights lq2))))))
