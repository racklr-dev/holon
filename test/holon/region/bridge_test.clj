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

(deftest signal-schema-validation-exact
  (is (br/valid-signal? (signal)))
  (is (= (signal) (br/validate-signal (signal))))
  (is (= 1 br/signal-version))
  (is (= #{:column :region :lattice :decision-head} br/source-kinds))
  (is (= #{:count :binary :categorical :binned :continuous :outcome :proposal} br/kinds))
  (testing "every required key missing is rejected with deterministic error"
    (doseq [k br/required-keys]
      (let [s (dissoc (signal) k)]
        (is (false? (br/valid-signal? s)) (str "missing " k))
        (let [err (try (br/validate-signal s) nil
                       (catch Throwable e (ex-data e)))]
          (is (= :invalid-belief-signal (:error err)))
          (is (some #{k} (:missing err)))))))
  (testing "type/range invariants"
    (doseq [bad [(assoc (signal) :signal-version 2)
                 (assoc (signal) :source-kind :bogus)
                 (assoc (signal) :kind :bogus)
                 (assoc (signal) :distribution [])
                 (assoc (signal) :epoch [])
                 (assoc (signal) :mean "bad")
                 (assoc (signal) :variance "bad")
                 (assoc (signal) :precision "bad")
                 (assoc (signal) :confidence "bad")
                 (assoc (signal) :calibrated? :yes)
                 (assoc (signal) :n-samples -1)
                 (assoc (signal) :n-samples 1.5)
                 (assoc (signal) :calibration [])
                 (assoc (signal) :regime [])
                 (assoc (signal) :provenance [])
                 (assoc (signal) :safety [])]]
      (is (false? (br/valid-signal? bad)))
      (is (thrown? Exception (br/validate-signal bad)))))
  (testing "all declared source kinds and kinds are accepted"
    (doseq [sk br/source-kinds]
      (is (br/valid-signal? (assoc (signal) :source-kind sk))))
    (doseq [k br/kinds]
      (is (br/valid-signal? (assoc (signal) :kind k))))))

(deftest disabled-bridge-bit-identity
  (let [b (br/make-bridge)
        b1 (br/subscribe b :topic :handler)
        b2 (br/publish-signal b1 (signal))
        b3 (br/publish-event b2 {:observations []})
        b4 (br/publish-actions b3 {:action :a :efference :a :outcome 1})
        b5 (br/publish-signal b4 {:invalid :signal})
        r (br/relay b5 {:from :unified :signals [(signal)]
                        :actions {:action :a} :results [{:r 1}]})]
    (is (br/disabled? b))
    (is (false? (:enabled? b)))
    (is (= b b1 b2 b3 b4 b5))
    (is (= b5 (:bridge r)))
    (is (= [] (:agent-in r) (:env-in r)))
    (is (br/disabled-identical? b b5))
    (is (= (schema/canonical-edn b) (schema/canonical-edn b5)))))

(deftest enabled-bridge-cadence-and-relay
  (let [s1 (signal)
        s2 (assoc (signal) :id :s2 :channel-id :ch2)
        s3 (assoc (signal) :id :s3 :channel-id :ch3)
        b0 (br/make-bridge {:enabled? true})
        b1 (br/subscribe b0 :topic :h1)
        b1b (br/subscribe b1 :topic :h2)
        b2 (br/publish-actions b1b {:action :a0 :efference :e0 :outcome 1})
        b3 (br/publish-actions b2 {:action :a1})
        b4 (br/publish-event b3 {:observations []})
        b5 (br/publish-signal b4 s1)
        b6 (br/publish-signal b5 s2)]
    (is (false? (br/disabled? b0)))
    (is (= #{:h1 :h2} (get-in b1b [:subscribers :topic])))
    (is (= [:a0 :a1] (:actions b4)))
    (is (= [:e0] (:efference b4)))
    (is (= [1] (:outcomes b4)))
    (is (= [{:observations []}] (:events b4)))
    (is (= [s1 s2] (:signals b6)))
    (is (= 2 (:published b6)))
    (is (thrown? Exception (br/publish-signal b6 {:bad true})))
    (testing "unified -> agent relay"
      (let [r (br/relay b0 {:from :unified :signals [s1 s2]
                            :actions {:action :a :efference :e :outcome 7}
                            :results [{:x 1} {:x 2}]})
            rb (:bridge r)]
        (is (= 2 (:published rb)))
        (is (= [s1 s2] (:signals rb)))
        (is (= [:a] (:actions rb)))
        (is (= [:e] (:efference rb)))
        (is (= [7] (:outcomes rb)))
        (is (= [{:signal s1 :source :unified} {:signal s2 :source :unified}]
               (:agent-in r)))
        (is (= [{:x 1} {:x 2}] (:env-in r)))))
    (testing "agent -> unified relay"
      (let [r (br/relay b0 {:from :agent :signals [s3]
                            :actions {:action :a :efference :e :outcome 9}
                            :results [{:y 2}]})
            rb (:bridge r)]
        (is (= [s3] (:signals rb)))
        (is (= 1 (:published rb)))
        (is (= [s3] (:agent-in r)))
        (is (= [{:y 2}] (:env-in r)))
        (is (= [:a] (:actions rb)))
        (is (= [:e] (:efference rb)))
        (is (= [9] (:outcomes rb)))))))
