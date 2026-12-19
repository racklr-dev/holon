(ns holon.region.cross-domain-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.bench.s1c-c0-fixtures :as fx]
            [holon.region.state :as st]))

(defn- reg-members [state]
  (into {} (for [[rid r] (:regions state)] [rid (set (:members r))])))

(deftest doom-bnm-network-variants
  (doseq [v [:full :withheld-channel-ids :withheld-modality-anchors :withheld-self-label
             :swapped-self-label :swapped-action-efference :withheld-all-hints]]
    (let [d (fx/doom-like v)
          parts (set (vals (reg-members (:state d))))]
      (is (= 4 (count parts)) (str "doom " v))
      (is (every? #(= 4 (count %)) parts))
      (is (= parts #{#{:col:0 :col:1 :col:2 :col:3}
                     #{:col:4 :col:5 :col:6 :col:7}
                     #{:col:8 :col:9 :col:10 :col:11}
                     #{:col:12 :col:13 :col:14 :col:15}}))))
  (doseq [v [:full :withheld-channel-ids :withheld-modality-anchors :withheld-all-hints :shuffled-anchors]]
    (let [b (fx/bnm-like v) parts (set (vals (reg-members (:state b))))]
      (is (= 3 (count parts)) (str "bnm " v))
      (is (= parts #{#{:col:0 :col:1 :col:2 :col:3}
                     #{:col:4 :col:5 :col:6 :col:7}
                     #{:col:8 :col:9 :col:10 :col:11}}))))
  (doseq [v [:full :withheld-protocol-labels :withheld-channel-ids :withheld-all-hints]]
    (let [n (fx/network-like v) parts (set (vals (reg-members (:state n))))]
      (is (= 2 (count parts)) (str "net " v))
      (is (= parts #{#{:col:0 :col:1 :col:2 :col:3} #{:col:4 :col:5 :col:6 :col:7}}))))
  (let [swap (fx/doom-like :swapped-action-efference)
        acts (frequencies (map (comp #(get % :action) :channels) (:events swap)))
        effs (frequencies (map (comp #(get % :efference) :channels) (:events swap)))]
    (is (= {:e0 160 :e1 40} acts))
    (is (= {:a0 134 :a1 66} effs))))

(deftest repo-e3-direct-parity-stationary
  (let [e3 (fx/tokenized-adapter)
        c (:counts e3)]
    (is (= 43 (:paths c))) (is (= 681 (:entities c)))
    (is (= 1695 (:calls c))) (is (= 313 (:held c)))
    (is (= 42 (:groups c))) (is (= 42 (:hierarchy c)))
    (is (= 1382 (:relations c))) (is (= 1313 (:events c))))
  (let [p (fx/direct-parity)
        members (reg-members (:s50 p))]
    (is (= 3 (count members)))
    (is (= #{#{:col:0 :col:1 :col:2 :col:3}
             #{:col:4 :col:5 :col:6 :col:7}
             #{:col:8 :col:9 :col:10 :col:11}} (set (vals members)))))
  (let [st (fx/stationary-input)
        s (:state st)]
    (is (= 2 (count (:regions s))))
    (is (= 8 (count (:columns s))))))
