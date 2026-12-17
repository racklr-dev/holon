(ns holon.scope.runtime-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.lattice.model :as lat]
            [holon.rng :as rng]
            [holon.scope.runtime :as rt]))

(defn- cfg
  ([] (cfg {}))
  ([overrides]
   (merge {:channels 1 :decays [0.5 0.93] :forget 0.995 :level-discount 0.95 :prior-weight 6.0
           :share {:mu 0.8 :self-same 0.6 :self-cross 0.01 :parent-same 0.05 :parent-cross 0.002
                   :neighbor-same 0.08 :neighbor-cross 0.001}
           :scale-split [0.6 0.4] :max-branching 0.95}
          overrides)))

(defn- variant [rng base noise]
  (let [keep (mapv base (rng/sample-indices rng (count base) 12))
        filler (rng/sample-indices rng (count noise) 8)
        bits (into (set keep) (map #(nth noise (long %)) filler))]
    (vec (sort bits))))

(deftest runtime-creates-lattice-nodes-as-scopes-appear
  (let [r (rng/make-rng 96)
        fam-a (vec (range 0 20))
        fam-b (vec (range 40 60))
        noise (vec (range 80 120))
        r0 (rt/make-runtime {:n 128 :fine-threshold 0.7 :coarse-threshold 0.25 :alpha 0.1} (cfg {}))
        steps (concat (for [_ (range 4)] [:a (variant r fam-a noise)])
                      (for [_ (range 4)] [:b (variant r fam-b noise)])
                      (for [_ (range 2)] [:a (variant r fam-a noise)]))
        [r1 infos]
        (reduce (fn [[rt infos] [fam sdr]]
                  (let [obs (double-array [(if (= fam :a) 2.0 0.3)])
                        [rt' info] (rt/observe! rt sdr obs)]
                    [rt' (conj infos (assoc info :fam fam))]))
                [r0 []] steps)
        model (:model r1)
        sc (:scope r1)
        coarse (filter #(= 1 (:level %)) (:nodes model))
        fine (filter #(= 0 (:level %)) (:nodes model))
        rates (lat/predict-rates model)]
    (testing "nodes are created dynamically, one per discovered scope"
      (is (= [true true] (:created (first infos))))
      (is (= (+ (count coarse) (count fine)) (count (:nodes model))))
      (is (= 2 (count coarse)))
      (is (> (count fine) 2)))
    (testing "fine nodes are children of their coarse parent"
      (is (every? #(seq (:children %)) coarse))
      (is (every? #(seq (:parents %)) fine))
      (is (= (count fine) (reduce + (map #(count (:children %)) coarse)))))
    (testing "observations reach the nodes and rates are issued for all of them"
      (is (= (set (map :id (:nodes model))) (set (keys rates))))
      (is (every? #(>= (aget ^doubles (get rates (:id %)) 0) 0.0) (:nodes model)))
      (is (every? #(> (aget ^doubles (:ybar % 0) 0) 0.0) (:nodes model))))))
