(ns holon.architecture-eow12-test
  (:require [clojure.test :refer [deftest is]]
            [holon.agent.arbiter :as arbiter]
            [holon.agent.grounding :as grounding]))

(defn- e12-approx= [a b]
  (< (Math/abs (- (double a) (double b))) 1.0e-9))

(deftest need-move-shaping-scales-with-need-span
  (let [small {:id :small :setpoint 1.0 :range [0.0 1.0]
               :weight 1.0 :exponent 1.0 :floor 0.0}
        large {:id :large :setpoint 100.0 :range [0.0 100.0]
               :weight 1.0 :exponent 1.0 :floor 0.0}
        s-small (grounding/make-outcome-schema [small] [] {:threshold 0.05})
        s-large (grounding/make-outcome-schema [large] [] {:threshold 0.05})
        idx (fn [schema need bin]
              (first (keep-indexed
                      (fn [i e]
                        (when (and (= need (:need e)) (= bin (:bin e))) i))
                      (:entries schema))))
        us (grounding/outcome-utilities s-small [small] {:small 0.6})
        ul (grounding/outcome-utilities s-large [large] {:large 60.0})
        si (fn [schema need bin] (idx schema need bin))]
    (is (e12-approx= (nth us (si s-small :small -1))
                     (nth ul (si s-large :large -1))))
    (is (e12-approx= (nth us (si s-small :small 1))
                     (nth ul (si s-large :large 1))))
    (is (< (double (nth ul (si s-large :large -1))) -0.01)
        "0-100 need utility is not drowned by span division")
    (is (> (double (nth ul (si s-large :large 1))) 0.01))))

(deftest arbiter-direct-value-and-td-path-parity
  (let [a (-> (arbiter/make-arbiter {:feature-width 4 :prior-var 0.04
                                     :sigma2 0.02 :explore :greedy})
              (arbiter/add-candidate 0)
              (arbiter/add-candidate 1)
              (arbiter/observe 0 [0 1] 1.0)
              (arbiter/observe 1 [1 2] 0.5))
        fm {0 [0 1] 1 [1 2]}
        direct (arbiter/value-estimates a fm)
        via-select (:means (second (arbiter/select
                                    (assoc a :explore :greedy) fm)))
        target (arbiter/td-target a 2.0 0.5 {:next-features-by-id fm})]
    (is (= direct via-select))
    (is (e12-approx= (+ 2.0 (* 0.5 (reduce max (vals direct)))) target))))

(deftest arbiter-rejects-non-adjacent-duplicate-features
  (let [a (-> (arbiter/make-arbiter {:feature-width 4})
              (arbiter/add-candidate 0))]
    (is (thrown-with-msg?
         Exception #"must be distinct"
         (arbiter/observe a 0 [0 1 0] 1.0)))))
