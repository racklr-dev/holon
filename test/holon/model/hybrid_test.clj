(ns holon.model.hybrid-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.experts.blend :as blend]
            [holon.model.hybrid :as hybrid]))

(deftest hybrid-leans-on-the-expert-that-can-use-context
  (testing "on context-dependent sequences a transition-only delta memory cannot
            resolve the branch, so the pool shifts weight to the temporal-memory
            expert and the hybrid beats the delta expert alone"
    (let [seqs [[0 1 2 3 4 5 0 1 2 3 4 5]
                [0 1 2 4 5 3 0 1 2 4 5 3]]
          h0 (hybrid/make-hybrid {:vocab 6 :seed 61})
          h (hybrid/train h0 seqs 25)
          ev (hybrid/evaluate h seqs)
          w (blend/weights (:pool h))]
      (is (> (aget w 0) 0.7) (str "TM weight " (aget w 0) " delta weight " (aget w 1)))
      (is (< (aget w 1) 0.3) (str "delta weight " (aget w 1)))
      (is (< (:hybrid-loss ev) (:delta-loss ev))
          (str "hybrid loss " (:hybrid-loss ev) " delta loss " (:delta-loss ev)))
      (is (<= (:hybrid-loss ev) (+ (:tm-loss ev) 1e-9))
          (str "hybrid loss " (:hybrid-loss ev) " tm loss " (:tm-loss ev)))
      (is (> (:accuracy ev) 0.85) (str "hybrid accuracy " (:accuracy ev))))))
