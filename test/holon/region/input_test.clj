(ns holon.region.input-test
  (:require [clojure.test :refer [deftest is testing]]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [holon.region.input :as input]
            [holon.region.bridge :as bridge]))

(defn- region-files []
  (->> (file-seq (io/file "src/holon/region"))
       (filter #(and (.isFile %) (str/ends-with? (.getName %) ".clj")))
       (map #(.getPath %)) (sort)))

(deftest input-contract-validation
  (is (map? (input/validate-event {:observations [{:token :a :features [0]}]})))
  (is (thrown? Exception (input/validate-event {:observations [{:features [0]}]})))
  (is (thrown? Exception (input/validate-event {:hints {:bad 1}})))
  (let [inp (input/validate-input
             {:entities [{:id :e0} {:id :e1}]
              :events [{:observations [{:entity-id :e0 :features [0]}]
                        :actions {:action :a0 :efference :a0}}]
              :channel-schemas {:ch {:type :categorical :K 4 :prior [1 1 1 1]
                                     :support-bins (mapv (fn [i] {:outcome i}) (range 4))}}})]
    (is (= 2 (count (:entities inp))))
    (is (not (input/self-label? inp :e0)))))

(deftest engine-token-scan-and-imports
  (let [banned #{"doom" "vizdoom" "ammo" "enemy" "threat" "pickup" "bnm" "cities"
                 "country" "countries" "market" "stock" "supply" "hostname"
                 "protocol" "repo" "treesitter"}
        compounds ["healthgathering" "defendthecenter" "supplychain" "repotoken" "vizdoom"]
        strip (fn [s] (-> s (str/replace #"\"(?:\\.|[^\"\\])*\"" "\"\"")
                          (str/replace #";[^\n]*" "")))
        files (region-files)
        tokens (mapcat (fn [f]
                         (mapcat #(str/split (str/lower-case %) #"[^a-z0-9_]+")
                                 (re-seq #"[A-Za-z][A-Za-z0-9_\-]*" (strip (slurp f)))))
                       files)
        bad (distinct (filter #(or (banned %) (some (fn [c] (str/includes? % c)) compounds)) tokens))]
    (is (= 13 (count files)))
    (is (empty? bad))
    (doseq [f files]
      (let [src (slurp f)]
        (is (not (re-find #"holon\.bench|doom\.|demos\.|scripts\." src))
            (str "domain import in " f))))))
