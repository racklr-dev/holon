(ns doom.attention-eval-test
  (:require [clojure.test :refer [deftest is testing]]
            [doom.attention-eval :as ae]))

(defn- row7 [drive selected]
  (let [items (mapv #(str "health-s" %) (range 7))]
    {:scenario "health_gathering"
     :drives {"health" drive}
     :items items
     :selected (vec (take selected items))
     :focus items
     :item-saliences (into {} (map (fn [id] [id 1.0]) items))}))

(deftest selection-diff-reports-all-rows-including-zero-drive
  (let [rows [(row7 0.0 6)
              (row7 1.0 6)
              (assoc (row7 0.0 7) :selected (vec (get (row7 0.0 7) :items)))]
        res (ae/summarize-trace rows 6)
        m (get res "health_gathering")]
    (testing "positive-drive applicable rows only include the driven row"
      (is (= 1 (long (:n m)))))
    (testing "selection-diff scans all trace rows, including zero-drive rows"
      (is (= 3 (long (get-in m [:selection-diff :n]))))
      (is (= 2 (long (get-in m [:selection-diff :diff]))))
      (is (< (Math/abs (- (double (get-in m [:selection-diff :diff-rate]))
                          (/ 2.0 3.0))) 1e-9)))
    (testing "max present/selected counts expose coverage gaps"
      (is (= 7 (long (get-in m [:selection-diff :max-present]))))
      (is (= 1 (long (get-in m [:selection-diff :max-missing])))))))
