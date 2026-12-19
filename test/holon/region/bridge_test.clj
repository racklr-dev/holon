(ns holon.region.bridge-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.region.bridge :as br]
            [holon.region.schema :as schema]))

(defn- signal []
  {:signal-version 1 :id :s1 :source-kind :region :source-id :region:0
   :epoch {:observation 1 :region-map 0 :output 0} :event-index 1
   :channel-id :ch :kind :binary :distribution {:type :beta :params {} :support []}
   :mean 0.5 :variance 0.25 :precision 4.0 :confidence 0.6 :calibrated? true
   :n-samples 10 :calibration {:ece 0.01 :log-score -0.7 :coverage 0.9 :reliability []}
   :regime {:flag :stable :probability 1.0}
   :provenance {:parents [] :columns [] :events [] :channels []}
   :safety {:floor? false :safe? true}})

(deftest signal-validation-and-bridge
  (is (br/valid-signal? (signal)))
  (is (thrown? Exception (br/validate-signal (dissoc (signal) :mean))))
  (testing "disabled bridge identity"
    (let [b (br/make-bridge)
          b1 (br/publish-signal b (signal))
          b2 (br/publish-event b {:observations []})
          b3 (br/publish-actions b {:action :a :efference :a :outcome 1})]
      (is (= b b1 b2 b3))
      (is (br/disabled? b))))
  (testing "enabled relay cadence/actions"
    (let [b (br/make-bridge {:enabled? true})
          b1 (br/publish-actions b {:action :a0 :efference :a0 :outcome 1})
          b2 (br/publish-signal b1 (signal))
          r (br/relay b2 {:from :unified :signals [(signal)] :actions {:action :a0}})]
      (is (= 1 (:published b2)))
      (is (= 1 (count (:actions b1))))
      (is (= 2 (count (:signals (:bridge r)))))
      (is (seq (:agent-in r))))))
