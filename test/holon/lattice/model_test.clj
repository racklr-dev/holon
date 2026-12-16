(ns holon.lattice.model-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.bench.hawkes :as hawkes]
            [holon.lattice.ledger :as ledger]
            [holon.lattice.model :as lat]))

(defn- cfg [overrides]
  (merge {:channels 1
          :decays [0.5 0.93]
          :forget 0.995
          :level-discount 0.95
          :prior-weight 6.0
          :share {:mu 0.8
                  :self-same 0.6 :self-cross 0.01
                  :parent-same 0.05 :parent-cross 0.002
                  :neighbor-same 0.08 :neighbor-cross 0.001}
          :scale-split [0.6 0.4]
          :max-branching 0.95}
         overrides))

(defn- run-online
  "Feed `bins` online; before each bin issue a ledger forecast of P(count>0)
  for [node channel] and resolve it after seeing the bin. Also tracks a
  simple expanding-mean climatology baseline. Returns per-bin Briers."
  [model bins node channel]
  (loop [t 0 m model
         led (ledger/make-ledger)
         clim-briers []
         model-briers []
         mean-rate 0.0
         n-seen 0]
    (if (< t (count bins))
      (let [bin (bins t)
            rates (lat/predict-rates m)
            ^doubles r (get rates node)
            rate (Math/max 0.0 (aget r (long channel)))
            p-model (- 1.0 (Math/exp (- rate)))
            p-clim (if (pos? n-seen)
                     (- 1.0 (Math/exp (- (/ mean-rate (double n-seen)))))
                     0.5)
            [led id] (ledger/issue! led {:prob p-model :node node :channel channel :t t})
            y (aget ^doubles (get bin node) (long channel))
            outcome (if (pos? y) 1 0)
            led (ledger/resolve! led id outcome)
            m (lat/observe! m t bin)]
        (recur (inc t) m led
               (conj clim-briers (* (- p-clim outcome) (- p-clim outcome)))
               (conj model-briers (* (- p-model outcome) (- p-model outcome)))
               (+ mean-rate y) (inc n-seen)))
      {:model m :ledger led :clim-brier clim-briers :model-brier model-briers})))

(defn- mean-brier [xs a b]
  (/ (reduce + (subvec (vec xs) a b)) (- b a)))

(deftest learns-excitation-and-beats-climatology
  (let [spec {:channels 1
              :nodes [{:id "src" :base [2.0]} {:id "dst" :base [0.25]}]
              :links [{:from "src" :to "dst" :decay 0.5 :matrix [[1.2]]}]}
        {:keys [bins]} (hawkes/simulate spec 600 42)
        mk (fn [with-link?]
             (lat/create {:nodes [{:id "src" :level 0}
                                  {:id "dst" :level 0
                                   :neighbors (if with-link? ["src"] [])}]} (cfg {})))
        {:keys [model ledger clim-brier model-brier]} (run-online (mk true) bins "dst" 0)
        flat-run (run-online (mk false) bins "dst" 0)
        w (lat/source-weight model "dst" "src" 0 0)
        mb (mean-brier model-brier 200 600)
        cb (mean-brier clim-brier 200 600)
        ls (ledger/scores ledger)]
    (testing "the learned neighbour excitation is positive"
      (is (pos? w))
      (is (> w 0.03) (str "learned source weight " w)))
    (testing "the forecast beats an online climatology baseline after burn-in"
      (is (< mb cb) (str "model brier " mb " clim " cb))
      (is (> (- 1.0 (/ mb cb)) 0.01) (str "brier skill " (- 1.0 (/ mb cb)))))
    (testing "a model with the neighbour link forecasts better than a flat model without it"
      (let [mb-flat (mean-brier (:model-brier flat-run) 200 600)]
        (is (< mb mb-flat) (str "with-link " mb " flat " mb-flat))))
    (testing "ledger scores match the recorded Brier"
      (is (= 600 (:n ls)))
      (is (< (Math/abs (- (:mean-brier ls) (mean-brier model-brier 0 600))) 1e-12)))))

(deftest noise-neighbour-is-shrunk-to-near-zero
  (let [spec {:channels 1
              :nodes [{:id "src" :base [2.0]}
                      {:id "noise" :base [2.0]}
                      {:id "dst" :base [0.25]}]
              :links [{:from "src" :to "dst" :decay 0.5 :matrix [[1.2]]}]}
        {:keys [bins]} (hawkes/simulate spec 1200 43)
        mk (fn [neighbors]
             (lat/create {:nodes [{:id "src" :level 0}
                                  {:id "noise" :level 0}
                                  {:id "dst" :level 0 :neighbors neighbors}]}
                         (cfg {})))
        full (run-online (mk ["src" "noise"]) bins "dst" 0)
        noise-only (run-online (mk ["noise"]) bins "dst" 0)
        model (:model full)
        w-src (lat/source-weight model "dst" "src" 0 0)
        w-noise (lat/source-weight model "dst" "noise" 0 0)
        mb-full (mean-brier (:model-brier full) 300 1200)
        mb-noise (mean-brier (:model-brier noise-only) 300 1200)]
    (testing "the signal link gets more weight than the noise link"
      (is (> w-src (* 1.5 (Math/abs (double w-noise))))
          (str "signal " w-src " vs noise " w-noise))
      (is (< w-noise 0.05) (str "noise weight " w-noise)))
    (testing "adding the noise neighbour does not forecast as well as the signal link"
      (is (< mb-full mb-noise) (str "full brier " mb-full " noise-only " mb-noise)))))

(deftest parent-context-helps-a-child-node
  (testing "a node reading its parent's state forecasts better than one without the parent link"
    (let [spec {:channels 1
                :nodes [{:id "region" :base [1.0]}
                        {:id "country" :base [0.2]}]
                :links [{:from "region" :to "country" :decay 0.5 :matrix [[0.9]]}]}
          {:keys [bins]} (hawkes/simulate spec 700 44)
          mk (fn [with-parent?]
               (lat/create {:nodes [{:id "region" :level 1}
                                    {:id "country" :level 0
                                     :parents (if with-parent? ["region"] [])}]}
                           (cfg {})))
          parent-run (run-online (mk true) bins "country" 0)
          flat-run (run-online (mk false) bins "country" 0)
          w (lat/source-weight (:model parent-run) "country" "region" 0 0)
          mb-parent (mean-brier (:model-brier parent-run) 200 700)
          mb-flat (mean-brier (:model-brier flat-run) 200 700)]
      (is (> w 0.01) (str "learned parent weight " w))
      (is (< mb-parent mb-flat)
          (str "parent brier " mb-parent " flat " mb-flat)))))

(deftest forgetting-tracks-a-regime-change
  (testing "a base-rate shift is tracked: the forecast rate drops after the shift"
    (let [bins-hi (:bins (hawkes/simulate {:channels 1 :nodes [{:id "dst" :base [3.0]}]} 400 45))
          bins-lo (:bins (hawkes/simulate {:channels 1 :nodes [{:id "dst" :base [0.4]}]} 300 46))
          model (lat/create {:nodes [{:id "dst" :level 0}]} (cfg {:forget 0.99}))
          [model preds-hi]
          (reduce (fn [[m ps] t]
                    (let [r (aget ^doubles (get (lat/predict-rates m) "dst") 0)
                          m (lat/observe! m t (nth bins-hi t))]
                      [m (conj ps r)]))
                  [model []] (range 400))
          [model preds-lo]
          (reduce (fn [[m ps] t]
                    (let [r (aget ^doubles (get (lat/predict-rates m) "dst") 0)
                          m (lat/observe! m (+ 400 t) (nth bins-lo t))]
                      [m (conj ps r)]))
                  [model []] (range 300))
          mean-hi (mean-brier preds-hi 300 400)
          mean-lo (mean-brier preds-lo 200 300)]
      (is (> mean-hi 2.0) (str "rate before shift " mean-hi))
      (is (< mean-lo (* 0.5 mean-hi)) (str "rate after shift " mean-lo " vs " mean-hi)))))

(deftest forecast-distributions-are-well-formed
  (let [spec {:channels 1
              :nodes [{:id "src" :base [2.0]} {:id "dst" :base [0.25]}]
              :links [{:from "src" :to "dst" :decay 0.5 :matrix [[1.2]]}]}
        {:keys [bins]} (hawkes/simulate spec 200 47)
        model (lat/create {:nodes [{:id "src" :level 0}
                                   {:id "dst" :level 0 :neighbors ["src"]}]} (cfg {}))
        model (reduce (fn [m t] (lat/observe! m t (nth bins t))) model (range 200))
        f1 (lat/forecast model {:sims 300 :seed 9})
        f2 (lat/forecast model {:sims 300 :seed 9})
        dst (get f1 "dst")
        dst2 (get f2 "dst")]
    (is (= (vec (:mean dst)) (vec (:mean dst2))) "same seed same forecast")
    (is (every? #(<= 0.0 % 1.0) (vec (:p-any dst))))
    (is (every? #(<= 0.0 %) (vec (:mean dst))))
    (is (every? true? (map <= (vec (:lo dst)) (vec (:hi dst)))))
    (is (> (aget ^doubles (:p-any dst) 0) 0.2))))
