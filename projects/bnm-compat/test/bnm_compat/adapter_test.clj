(ns bnm-compat.adapter-test
  (:require [bnm-compat.adapter :as adapter]
            [bnm.core]
            [clojure.test :refer [deftest is testing]]))

(deftest compat-bnm-core-is-the-loaded-facade
  (is (true? bnm.core/compat-facade)
      "the compat src/bnm/core.clj must precede the bnm dependency on the classpath")
  (is (fn? bnm.core/create))
  (is (fn? bnm.core/load))
  (is (fn? bnm.core/save!))
  (is (fn? bnm.core/outlook))
  (is (fn? bnm.core/drivers))
  (is (fn? bnm.core/label)))

(deftest config-mapping-is-bnm-reference-semantics
  (let [cfg (adapter/merge-config {:forget 0.5 :shock {:sd 0.1}})
        hc (adapter/holon-config cfg)]
    (is (= 7 (:bin-days cfg)))
    (is (= 0.5 (:forget cfg)))
    (is (= 0.1 (get-in cfg [:shock :sd])))
    (is (= 20.0 (get-in cfg [:shock :volume])))
    (is (= 6 (:channels hc)))
    (is (= 0.0 (:alpha-l1 hc)))
    (is (= :total (:prior-normalize hc)))
    (is (= :constant-rate (:disp-update hc)))
    (is (= :posterior-nb (:forecast-mode hc)))
    (is (false? (:cusum-enabled hc)))
    (is (= 0.5 (:forget hc)))
    (is (= adapter/channels (:channel-names hc)))
    (is (= :coverage (get-in (adapter/merge-config {}) [:spread-mode])))
    (is (= #{:country} (get-in (adapter/merge-config {}) [:bottom-up])))
    (is (true? (get-in (adapter/merge-config {}) [:param-uncertainty])))
    (is (ifn? (:kind-fn hc)))
    (is (= 2 (:workers (adapter/holon-config
                        (adapter/merge-config {:workers 2})))))))

(deftest kinds-annotated-and-labels
  (let [st {:tracked {} :nodes [{:id "USA" :level 2}
                                {:id "USA:OPP" :level 1}
                                {:id "USA.01" :level 1}
                                {:id "USA|FRA" :level 0 :kind :custom}]}
        a (adapter/annotate-structure st)]
    (is (= :country (:kind (first (:nodes a)))))
    (is (= :actor (:kind (second (:nodes a)))))
    (is (= :province (:kind (nth (:nodes a) 2))))
    (is (= :custom (:kind (nth (:nodes a) 3)))))
  (is (= "Ukraine" (adapter/label "UKR")))
  (is (= "Ukraine: opposition" (adapter/label "UKR:OPP")))
  (is (= "Ukraine: Kyiv City" (adapter/label "UKR.12")))
  (is (= "USA|FRA" (adapter/label "USA|FRA"))))
