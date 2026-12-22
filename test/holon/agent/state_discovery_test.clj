(ns holon.agent.state-discovery-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.state-discovery :as sd]))

(defn- candidate
  ([context burst] (candidate context burst :room/a))
  ([context burst parent]
   {:parent-id parent :context-bits (vec context) :burst-rate burst}))

(defn- run [state candidates]
  (reduce
   (fn [[st proposals] candidate]
     (let [{:keys [state proposal]} (sd/consider-alias st candidate)]
       [state (if proposal (conj proposals proposal) proposals)]))
   [state nil]
   candidates))

(deftest repeated-stable-paths-do-not-allocate-states
  (let [candidates (repeat 12 (candidate [4 5] 0.0))
        [_ proposals] (run (sd/make-state) candidates)]
    (is (empty? proposals)
        "low-error repeated trajectories into one place do not split")))

(deftest changing-or-bursting-context-does-not-split
  (let [candidates (map #(candidate [%] 1.0) (range 32))
        [_ proposals] (run (sd/make-state) candidates)]
    (is (empty? proposals)
        "bursting cells and changing trajectories cannot multiply states")))

(deftest persistent-error-then-stable-context-produces-bounded-split
  (let [candidates (concat (repeat 4 (candidate [8 9] 1.0))
                           (repeat 4 (candidate [8 9] 0.0))
                           [(candidate [8 9] 0.0)])
        [state proposals] (run (sd/make-state) candidates)]
    (is (= 1 (count proposals)))
    (is (= :room/a (:parent-id (first proposals))))
    (is (= [8 9] (:context-bits (first proposals))))
    (is (= 1 (count (get-in state [:aliases :room/a :contexts]))))
    (is (empty? (get-in state [:splits]))
        "proposal is returned once, not emitted as an unbounded sequence")
    (is (= state (edn/read-string (pr-str state)))
        "discovery state is deterministic EDN")))

(deftest context-cap-prevents-state-explosion
  (let [candidates (mapcat (fn [context]
                             (concat (repeat 4 (candidate [context] 1.0))
                                     (repeat 4 (candidate [context] 0.0))))
                           (range 8))
        [_ proposals] (run (sd/make-state {:max-contexts-per-parent 2})
                           candidates)]
    (is (= 2 (count proposals))
        "only the configured number of distinct contexts can split")))
