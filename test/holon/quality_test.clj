(ns holon.quality-test
  "Synthetic unit tests for the opt-in jolt-metrics quality gate/runner.
  Run with: jolt -M:quality selftest. Not registered in the default test loop."
  (:require [clojure.test :refer [deftest is testing]]
            [clojure.edn :as edn]
            [clojure.string :as str]
            [holon.quality :as q]))

(defn- entry
  ([name score] (entry name score {}))
  ([name score metrics]
   {:kind :function
    :name name
    :path "src/example.clj"
    :line 10
    :end-line 20
    :score score
    :severity :warning
    :metrics (merge {:cyclomatic 12 :cognitive 16 :lines 22
                     :maintainability 30.0 :params 2 :nesting 4}
                    metrics)
    :violations [{:rule :cyclomatic :value 12 :limit 10 :band :warning}]}))

(defn- lint
  ([rule level] (lint rule level 10 "message"))
  ([rule level line message]
   {:path "src/example.clj" :line line :column 1
    :rule rule :level level :message message}))

(defn- dup-pair
  ([an bn] (dup-pair "src/a.clj" an 10 "src/b.clj" bn 20 0.1))
  ([pa an la pb bn lb dist]
   {:distance dist
    :a {:path pa :name an :line la :end-line (+ la 5)}
    :b {:path pb :name bn :line lb :end-line (+ lb 5)}}))

(defn- result
  [{:keys [queue lints errors files duplicates duplicate-defs]
    :or {queue [] lints [] errors [] duplicates [] duplicate-defs []}}]
  (let [files (or files (vec (distinct (map #(hash-map :path (:path %))
                                            (concat queue lints errors)))))]
    {:queue queue
     :lints lints
     :errors errors
     :files files
     :duplicates duplicates
     :duplicate-defs duplicate-defs
     :summary {:files (count (distinct (map :path (concat queue lints errors))))
               :unreadable (count errors)
               :lints (count lints)}}))

(defn- baseline
  ([res] (baseline res "cfg-sha"))
  ([res cfg]
   (q/baseline-from-result res
                           cfg
                           {:analyze-dir "."
                            :tool (q/tool-info)
                            :analysis-profile {:git false :abstractions false}})))

(defn- ctx
  ([cfg] (ctx cfg "."))
  ([cfg dir]
   {:config-sha256 cfg
    :analyze-dir dir
    :tool (q/tool-info)}))

(deftest pass-case
  (let [res (result {:queue [(entry "f" 12.0)]
                     :lints [(lint :redundant-let :warning)]})
        b (baseline res)]
    (testing "identical queue and lints pass"
      (is (true? (:ok? (q/evaluate-gate b res (ctx "cfg-sha")))))
      (is (true? (get-in (q/evaluate-gate b res (ctx "cfg-sha"))
                         [:checks :duplicates])))
      (is (true? (get-in (q/evaluate-gate b res (ctx "cfg-sha"))
                         [:checks :duplicate-defs]))))
    (testing "baseline schema metadata"
      (is (= 2 (:schema-version b)))
      (is (= [] (:duplicates b))))
    (testing "canonical baseline round-trip"
      (is (= b (edn/read-string (q/baseline-edn b))))
      (is (= (q/baseline-edn b)
             (q/baseline-edn (edn/read-string (q/baseline-edn b))))))))

(deftest new-queue-entry-fails
  (let [old (result {:queue [(entry "f" 12.0)]})
        b (baseline old)
        now (result {:queue [(entry "f" 12.0) (entry "g" 9.0)]})
        verdict (q/evaluate-gate b now (ctx "cfg-sha"))]
    (is (false? (:ok? verdict)))
    (is (false? (get-in verdict [:checks :queue])))
    (is (= ["g"] (map :name (get-in verdict [:queue-diff :new]))))))

(deftest worse-queue-entry-fails
  (let [old (result {:queue [(entry "f" 12.0)]})
        b (baseline old)
        now (result {:queue [(entry "f" 14.0 {:cyclomatic 14})]})
        verdict (q/evaluate-gate b now (ctx "cfg-sha"))]
    (is (false? (:ok? verdict)))
    (is (false? (get-in verdict [:checks :queue])))
    (is (= 1 (count (get-in verdict [:queue-diff :worse]))))
    (is (= "f" (get-in verdict [:queue-diff :worse 0 :entry :name])))))

(deftest fixed-entry-allowed
  (let [old (result {:queue [(entry "f" 12.0)]})
        b (baseline old)
        now (result {:files [{:path "src/example.clj"}]})
        verdict (q/evaluate-gate b now (ctx "cfg-sha"))]
    (is (true? (:ok? verdict)))
    (is (true? (get-in verdict [:checks :queue])))
    (is (= ["f"] (map :name (get-in verdict [:queue-diff :fixed]))))))

(deftest lint-new-warning-or-error-fails-and-fixed-allowed
  (let [old-res (result {:lints [(lint :redundant-let :warning 10 "old")]})
        b (baseline old-res)]
    (testing "new warning fails"
      (let [now (result {:lints [(lint :redundant-let :warning 10 "old")
                                 (lint :missing-else-branch :warning 12 "new")]})
            verdict (q/evaluate-gate b now (ctx "cfg-sha"))]
        (is (false? (:ok? verdict)))
        (is (false? (get-in verdict [:checks :lints])))))
    (testing "new error fails"
      (let [now (result {:lints [(lint :redundant-let :warning 10 "old")
                                 (lint :case-duplicate-test :error 20 "bad")]})
            verdict (q/evaluate-gate b now (ctx "cfg-sha"))]
        (is (false? (:ok? verdict)))
        (is (false? (get-in verdict [:checks :lints]))))))
  (testing "fixed warning allowed"
    (let [old-res (result {:lints [(lint :redundant-let :warning 10 "old")
                                   (lint :missing-else-branch :warning 12 "gone")]})
          b (baseline old-res)
          now (result {:lints [(lint :redundant-let :warning 10 "old")]})
          verdict (q/evaluate-gate b now (ctx "cfg-sha"))]
      (is (true? (:ok? verdict)))
      (is (true? (get-in verdict [:checks :lints]))))))

(deftest info-lint-allowed-and-line-shift-insensitive
  (let [old-res (result {:lints [(lint :redundant-nested-call :info 5 "info")]})
        b (baseline old-res)
        now (result {:lints [(lint :redundant-nested-call :info 99 "info")
                             (lint :copying-pop :info 100 "another info")]})
        verdict (q/evaluate-gate b now (ctx "cfg-sha"))]
    (is (true? (:ok? verdict)))
    (is (true? (get-in verdict [:checks :lints])))
    (is (= 1 (count (get-in verdict [:lint-diff :new-info]))))))

(deftest analyzer-error-fails
  (let [res (result {:errors [{:path "src/broken.clj" :error "bad read"}]})
        b (baseline (result {}))
        verdict (q/evaluate-gate b res (ctx "cfg-sha"))]
    (is (false? (:ok? verdict)))
    (is (false? (get-in verdict [:checks :errors])))
    (is (= 1 (count (:errors verdict))))))

(deftest baseline-metadata-mismatch-fails
  (let [res (result {})
        b (baseline res "old-cfg")]
    (testing "config hash mismatch"
      (let [v (q/evaluate-gate b res (ctx "new-cfg"))]
        (is (false? (:ok? v)))
        (is (false? (get-in v [:checks :metadata])))))
    (testing "analyze dir mismatch"
      (let [v (q/evaluate-gate b res (ctx "old-cfg" "src"))]
        (is (false? (:ok? v)))
        (is (false? (get-in v [:checks :metadata])))))
    (testing "tool tag/sha mismatch"
      (let [v (q/evaluate-gate b res (assoc (ctx "old-cfg")
                                            :tool (assoc (q/tool-info) :sha "deadbeef")))]
        (is (false? (:ok? v)))
        (is (false? (get-in v [:checks :metadata])))))
    (testing "schema version mismatch"
      (let [v (q/evaluate-gate (assoc b :schema-version 999) res (ctx "old-cfg"))]
        (is (false? (:ok? v)))
        (is (false? (get-in v [:checks :metadata])))))
    (testing "old schema 1 baseline fails metadata clearly"
      (let [v (q/evaluate-gate (assoc b :schema-version 1) res (ctx "old-cfg"))]
        (is (false? (:ok? v)))
        (is (false? (get-in v [:checks :metadata])))
        (is (some #(str/includes? % "expected 2")
                  (:metadata-issues v)))))))

(deftest baseline-determinism
  (let [r1 (result {:queue [(entry "b" 8.0) (entry "a" 12.0)]
                    :lints [(lint :redundant-let :warning 10 "x")
                            (lint :redundant-let :warning 30 "x")]})
        b1 (baseline r1 "cfg")
        b2 (baseline (assoc r1 :lints (vec (reverse (:lints r1)))) "cfg")]
    (is (= (q/baseline-edn b1) (q/baseline-edn b2)))
    (is (= {:path "src/example.clj" :rule :redundant-let :level :warning
            :message "x" :count 2}
           (first (:lints b1))))
    (is (every? #(= #{:kind :path :name :score :metrics} (set (keys %)))
                (:queue b1))))
  (testing "known SHA-256 vectors"
    (is (= "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
           (q/sha256 "")))
    (is (= "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
           (q/sha256 "abc")))))

(deftest duplicate-name-queue-order-pairing
  (let [hi (entry "dup" 20.0)
        lo (entry "dup" 10.0)
        old-res (result {:queue [hi lo]})
        b (baseline old-res)]
    (testing "same order and scores pass"
      (is (true? (:ok? (q/evaluate-gate
                        b
                        (result {:queue [(entry "dup" 20.0) (entry "dup" 10.0)]})
                        (ctx "cfg-sha"))))))
    (testing "worsened duplicate in queue order fails"
      (let [v (q/evaluate-gate b
                               (result {:queue [(entry "dup" 22.0) (entry "dup" 10.0)]})
                               (ctx "cfg-sha"))]
        (is (false? (:ok? v)))
        (is (= 1 (count (get-in v [:queue-diff :worse]))))))
    (testing "reversed duplicate order changes pairing (order-sensitive)"
      (let [v (q/evaluate-gate b
                               (result {:queue [(entry "dup" 10.0) (entry "dup" 20.0)]})
                               (ctx "cfg-sha"))]
        (is (false? (:ok? v)))
        (is (= 1 (count (get-in v [:queue-diff :worse]))))
        (is (= 1 (count (get-in v [:queue-diff :improved]))))))))

(deftest new-duplicate-family-fails
  (let [old-res (result {:duplicates [(dup-pair "alpha" "beta")]})
        b (baseline old-res)]
    (testing "same family with shifted lines and different distance passes"
      (let [now (result {:duplicates [(dup-pair "src/a.clj" "alpha" 99
                                                "src/b.clj" "beta" 140 0.29)]})
            v (q/evaluate-gate b now (ctx "cfg-sha"))]
        (is (true? (:ok? v)))
        (is (true? (get-in v [:checks :duplicates])))
        (is (= 1 (get-in v [:duplicate-diff :unchanged])))))
    (testing "swapped endpoint order is the same family"
      (let [now (result {:duplicates [(dup-pair "src/b.clj" "beta" 20
                                                "src/a.clj" "alpha" 10 0.05)]})
            v (q/evaluate-gate b now (ctx "cfg-sha"))]
        (is (true? (:ok? v)))
        (is (true? (get-in v [:checks :duplicates])))))
    (testing "new duplicate family fails"
      (let [now (result {:duplicates [(dup-pair "alpha" "beta")
                                      (dup-pair "gamma" "delta")]})
            v (q/evaluate-gate b now (ctx "cfg-sha"))]
        (is (false? (:ok? v)))
        (is (false? (get-in v [:checks :duplicates])))
        (is (= 1 (count (get-in v [:duplicate-diff :new]))))
        (is (= [[{:path "src/a.clj" :name "gamma"}
                 {:path "src/b.clj" :name "delta"}]]
               (get-in v [:duplicate-diff :new])))))))

(deftest fixed-duplicate-family-allowed
  (let [old-res (result {:duplicates [(dup-pair "alpha" "beta")
                                      (dup-pair "gamma" "delta")]})
        b (baseline old-res)
        now (result {:duplicates [(dup-pair "alpha" "beta")]})
        v (q/evaluate-gate b now (ctx "cfg-sha"))]
    (is (true? (:ok? v)))
    (is (true? (get-in v [:checks :duplicates])))
    (is (= 1 (count (get-in v [:duplicate-diff :fixed]))))
    (is (= 1 (get-in v [:duplicate-diff :unchanged])))))

(deftest duplicate-top-level-defs-fail
  (let [b (baseline (result {}))]
    (testing "no duplicate defs pass"
      (let [v (q/evaluate-gate b (result {:duplicate-defs []}) (ctx "cfg-sha"))]
        (is (true? (:ok? v)))
        (is (true? (get-in v [:checks :duplicate-defs])))))
    (testing "duplicate defs fail clearly"
      (let [now (result {:duplicate-defs [["src/a.clj" ["foo"]]]})
            v (q/evaluate-gate b now (ctx "cfg-sha"))]
        (is (false? (:ok? v)))
        (is (false? (get-in v [:checks :duplicate-defs])))
        (is (= [["src/a.clj" ["foo"]]] (:duplicate-defs v)))))))

(deftest baseline-duplicate-families-canonical
  (let [res (result {:duplicates [(dup-pair "gamma" "delta")
                                  (dup-pair "src/b.clj" "beta" 20
                                            "src/a.clj" "alpha" 10 0.2)
                                  (dup-pair "alpha" "beta")
                                  (dup-pair "src/a.clj" "gamma" 50
                                            "src/b.clj" "delta" 60 0.01)]})
        b (baseline res)]
    (is (= 2 (:schema-version b)))
    (is (= [[{:path "src/a.clj" :name "alpha"}
             {:path "src/b.clj" :name "beta"}]
            [{:path "src/a.clj" :name "gamma"}
             {:path "src/b.clj" :name "delta"}]]
           (:duplicates b)))
    (is (= b (edn/read-string (q/baseline-edn b))))
    (is (= (q/baseline-edn b)
           (q/baseline-edn (edn/read-string (q/baseline-edn b)))))))

(deftest task-args-forwarding
  (let [s (slurp "deps.edn")]
    (is (str/includes? s "(apply jolt \"-M:quality\" \"quality\" *command-line-args*)"))
    (is (str/includes? s "(apply jolt \"-M:quality\" \"report\" *command-line-args*)"))
    (is (str/includes? s "(apply jolt \"-M:quality\" \"baseline\" *command-line-args*)"))))
