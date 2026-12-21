(ns holon.bench.perception-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.bench.perception :as bench]
            [holon.canonical :as canon]))

(defn- approx? [a b tol]
  (< (Math/abs (- (double a) (double b))) (double tol)))

(deftest perception-benchmark-is-deterministic-and-complete
  (let [s1 (bench/run-all)
        s2 (bench/run-all)]
    (is (= s1 s2) "perception benchmark is deterministic zero-RNG")
    (is (= 1 (:schema-version s1)))
    (is (= :perception (:benchmark s1)))
    (is (true? (:no-rng s1)))
    (is (= #{:multi-room :aliased-room :sensory-dropout :drift}
           (set (keys (:scenarios s1)))))
    (doseq [kind [:multi-room :aliased-room :sensory-dropout :drift]
            arm bench/arms]
      (let [m (get-in s1 [:scenarios kind :arms arm])]
        (is (map? m) (str kind " " arm))
        (is (<= 0.0 (double (:accuracy m)) 1.0))
        (is (<= 0.0 (double (:brier m))))
        (is (<= 0.0 (double (:ece m)) 1.0))
        (is (number? (:novelty-separation m)))
        (is (pos? (double (:novelty-separation m))))))
    (testing "canonical EDN summary round-trips"
      (is (= s1 (edn/read-string (canon/canonical-edn s1)))))))

(deftest aliased-room-disambiguation-and-top-down-ablation
  (let [arms (get-in (bench/run-all) [:scenarios :aliased-room :arms])
        full (:inference arms)
        broken (:inference-broken-coupling arms)
        shuffled (:inference-shuffled-coupling arms)
        ground (:grounding arms)
        soft (:scope-soft arms)]
    (is (>= (double (:accuracy full)) 0.95))
    (is (>= (double (:ambiguous-accuracy full)) 0.95))
    (is (> (double (:accuracy full)) (double (:accuracy ground))))
    (is (> (double (:accuracy full)) (double (:accuracy soft))))
    (is (> (double (:ambiguous-accuracy full))
           (double (:ambiguous-accuracy ground))))
    (is (> (double (:ambiguous-accuracy full))
           (double (:ambiguous-accuracy soft))))
    (is (< (double (:brier full)) (double (:brier ground))))
    (is (< (double (:brier full)) (double (:brier soft))))
    (is (< (double (:accuracy broken)) (double (:accuracy full)))
        "broken uniform coupling removes top-down disambiguation")
    (is (< (double (:ambiguous-accuracy broken))
           (double (:ambiguous-accuracy full))))
    (is (< (double (:accuracy shuffled)) (double (:accuracy broken)))
        "shuffled top-down coupling biases aliased states")
    (is (<= (double (:ambiguous-accuracy shuffled)) 0.05))
    (is (pos? (double (:novelty-separation full))))))

(deftest dropout-drift-and-baseline-comparison
  (let [s (bench/run-all)
        drop (get-in s [:scenarios :sensory-dropout :arms])
        drift (get-in s [:scenarios :drift :arms])
        multi (get-in s [:scenarios :multi-room :arms])]
    (is (>= (double (get-in drop [:inference :accuracy])) 0.9))
    (is (> (double (get-in drop [:inference :accuracy]))
           (double (get-in drop [:grounding :accuracy]))))
    (is (> (double (get-in drop [:inference :accuracy]))
           (double (get-in drop [:scope-soft :accuracy]))))
    (is (< (double (get-in drop [:inference :ece]))
           (double (get-in drop [:scope-soft :ece]))))
    (is (< (double (get-in drop [:inference :brier]))
           (double (get-in drop [:grounding :brier]))))
    (is (< (double (get-in drop [:inference-shuffled-coupling :accuracy]))
           (double (get-in drop [:inference :accuracy])))
        "shuffled coupling degrades dropout disambiguation")
    (is (>= (double (get-in drift [:inference :post-drift-accuracy])) 0.9))
    (is (> (double (get-in drift [:inference :post-drift-accuracy]))
           (double (get-in drift [:grounding :post-drift-accuracy]))))
    (is (> (double (get-in drift [:inference :post-drift-accuracy]))
           (double (get-in drift [:scope-soft :post-drift-accuracy]))))
    (is (< (double (get-in drift [:inference :brier]))
           (double (get-in drift [:scope-soft :brier]))))
    (is (>= (double (get-in multi [:inference :accuracy])) 0.99))
    (is (approx? 0.0 (double (get-in multi [:inference :brier])) 1e-3))
    (is (<= (double (get-in multi [:inference :ece]))
            (double (get-in multi [:scope-soft :ece]))))))

(deftest write-summary-roundtrip
  (let [dir (str "target/perception-test-" (System/nanoTime))
        summary (bench/run-all)]
    (bench/run-and-write! dir summary)
    (let [text (slurp (str dir "/summary.edn"))]
      (is (= text (str (canon/canonical-edn summary) "\n")))
      (is (= summary (edn/read-string text))))))
