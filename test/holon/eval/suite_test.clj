(ns holon.eval.suite-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.bench.hawkes :as hawkes]
            [holon.eval.suite :as suite]
            [holon.lattice.model :as lat]))

(defn- cfg []
  {:channels 1 :decays [0.5 0.93] :forget 0.98 :level-discount 0.95 :prior-weight 0.02
   :share {:mu 0.5 :self-same 0.1 :self-cross 0.01 :parent-same 0.2 :parent-cross 0.002
           :neighbor-same 0.4 :neighbor-cross 0.001}
   :scale-split [0.85 0.15] :max-branching 0.95})

(defn- shifted-bins
  "Build bins with an extra placebo node whose counts are `src` shifted by
  `shift` bins cyclically: same marginal process, no mechanism for dst."
  [bins src-id shift]
  (let [n (count bins)
        shifted (mapv (fn [i] (get (nth bins (mod (+ i shift) n)) src-id)) (range n))]
    (mapv (fn [i b] (assoc b "placebo" (nth shifted i))) (range n) bins)))

(deftest bursty-climatology-baseline-is-calibrated
  (let [n 1000
        bins (mapv (fn [i]
                     {"dst" (double-array
                             [(if (zero? (mod i 10)) 100.0 0.0)])})
                   (range n))
        model (lat/create {:nodes [{:id "dst" :level 0}]} (cfg))
        res (suite/run-online model bins "dst" 0)
        skip 50
        mean-of (fn [xs]
                  (/ (reduce + (drop skip xs)) (double (- n skip))))
        clim-brier (mean-of (:clim-brier res))
        const-brier (mean-of
                     (map (fn [i]
                            (let [y (if (zero? (mod i 10)) 1.0 0.0)]
                              (* (- 0.1 y) (- 0.1 y))))
                          (range n)))
        skill (- 1.0 (/ const-brier clim-brier))]
    (is (< (Math/abs (- clim-brier 0.09)) 0.05)
        (str "bursty baseline brier " clim-brier " should be near the calibrated 0.1 rate"))
    (is (< clim-brier 0.2)
        (str "raw-count Poisson baseline returns " clim-brier))
    (is (< (Math/abs skill) 0.1)
        (str "constant 0.1 forecast skill vs baseline " skill " should not be inflated"))))

(deftest nested-and-placebo-selection
  (let [spec {:channels 1
              :nodes [{:id "src" :base [2.0]} {:id "dst" :base [0.25]}]
              :links [{:from "src" :to "dst" :decay 0.5 :matrix [[1.2]]}]}
        nested {:nodes [{:id "src" :level 0}
                        {:id "placebo" :level 0}
                        {:id "dst" :level 0}]}
        full {:nodes [{:id "src" :level 0}
                      {:id "placebo" :level 0}
                      {:id "dst" :level 0 :neighbors ["src"]}]}
        placebo {:nodes [{:id "src" :level 0}
                         {:id "placebo" :level 0}
                         {:id "dst" :level 0 :neighbors ["placebo"]}]}
        opts-for (fn [seed]
                   (let [bins (shifted-bins (:bins (hawkes/simulate spec 900 seed)) "src" 400)]
                     {:structure-nested nested :structure-full full :structure-placebo placebo
                      :cfg (cfg) :bins bins :target "dst" :channel 0 :burnin 200}))]
    (testing "the real link passes nested and beats its placebo across seeds"
      (doseq [seed [42 43 44 45 46 47 48 49 50 51 52 53]]
        (let [res (suite/nested-placebo (opts-for seed))]
          (is (:pass? res)
              (str "seed " seed " nested " (:nested-gain res) " placebo " (:placebo-gain res)))
          (is (> (:nested-gain res) 1e-4)
              (str "seed " seed " nested gain " (:nested-gain res)))
          (is (> (- (:nested-gain res) (:placebo-gain res)) 1e-4)
              (str "seed " seed " nested " (:nested-gain res) " placebo " (:placebo-gain res))))))
    (testing "swapping the real link for the placebo fails the same test"
      (let [res2 (suite/nested-placebo (assoc (opts-for 42)
                                              :structure-full placebo
                                              :structure-placebo full))]
        (is (not (:pass? res2))
            (str "nested gain " (:nested-gain res2) " placebo gain " (:placebo-gain res2)))))
    (testing "the ledger has one resolved forecast per bin"
      (let [res (suite/nested-placebo (opts-for 42))]
        (is (= 900 (:n (:ledger-scores (:full res)))))))))
