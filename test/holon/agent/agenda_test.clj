(ns holon.agent.agenda-test
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.agenda :as ag]))

(defn- approx= [a b] (< (Math/abs (- (double a) (double b))) 1e-9))

(deftest agenda-ranking-aging-expiry-and-capacity
  (let [a0 (ag/make-agenda {:max-entries 3 :ttl 5 :floor 0.1
                            :aging-rate 0.1 :aging-cap 1.0 :hysteresis 0.5})
        a1 (ag/update-agenda a0 {:health {:drive 0.4 :kind :health}
                                 :ammo {:drive 0.3 :kind :ammo}})
        scores (map :score (ag/ranking a1))
        a2 (reduce (fn [a _] (ag/update-agenda a {})) a1 (range 12))
        e-health (get-in a2 [:entries :health])]
    (is (= [:health :ammo] (map :id (ag/ranking a1))))
    (is (>= (first scores) (second scores)))
    (is (= :expired (:status e-health))
        "strong unserved concern ages then expires with a recorded reason, never silent drop")
    (is (some #(= :expired (:kind %)) (:log a2)))
    (is (empty? (ag/ranking a2)))))

(deftest agenda-hysteresis-promotion-and-preemption
  (let [a0 (ag/make-agenda {:hysteresis 0.2 :cooldown 1 :decay-rate 0.0})
        a1 (ag/update-agenda a0 {:health {:drive 0.6} :ammo {:drive 0.5}})
        a2 (ag/update-agenda a1 {:health {:drive 0.55} :ammo {:drive 0.7}})
        a3 (ag/resolve-concern (ag/update-agenda a2 {}) :health {:value 1.0})
        a4 (ag/update-agenda a3 {:ammo {:drive 0.4} :curiosity {:curiosity 0.3}})
        a5 (ag/update-agenda a4 {:health {:drive 0.1} :ammo {:drive 0.4}
                                 :curiosity {:curiosity 2.0}})]
    (is (= :health (:active a1)))
    (is (= :health (:active a2)) "dominant active stays within hysteresis margin")
    (is (= :ammo (:active (ag/update-agenda a2 {:health {:drive 0.1} :ammo {:drive 0.9}})))
        "critical challenger preempts past hysteresis")
    (is (= :ammo (:active a4))
        "after health resolves, next ranked concern (ammo) becomes active")
    (is (= :curiosity (:active a5))
        "strong curiosity can preempt once above margin")
    (is (= [:ammo] (ag/focus a4 1)))))

(deftest agenda-default-off-deterministic-edn
  (let [a0 (ag/make-agenda {})
        a1 (ag/update-agenda a0 {:a {:drive 0.5} :b {:drive 0.5}})]
    (is (= (ag/ranking a1) (ag/ranking a1)))
    (is (= a1 (edn/read-string (pr-str a1))))
    (is (= :a (:active a1)) "ties break deterministically by id")))


(deftest agenda-aging-lifts-and-recurring-concerns-survive
  (let [a0 (ag/make-agenda {:max-entries 8 :floor 0.01 :decay-rate 0.0
                            :aging-rate 0.05 :aging-cap 1.0 :ttl 100
                            :hysteresis 0.0})
        a1 (ag/update-agenda a0 {:incumbent {:drive 0.8}
                                 :health {:drive 0.4}})
        s1 (get-in a1 [:entries :health :score])
        a2 (ag/update-agenda a1 {:incumbent {:drive 0.8}
                                 :health {:drive 0.4}})
        s2 (get-in a2 [:entries :health :score])
        d0 (ag/make-agenda {:max-entries 8 :floor 0.01 :decay-rate 0.05
                            :aging-rate 0.0 :ttl 100})
        d1 (ag/update-agenda d0 {:incumbent {:drive 0.8}
                                 :health {:drive 0.4}})
        d2 (ag/update-agenda d1 {})
        ds1 (get-in d1 [:entries :health :score])
        ds2 (get-in d2 [:entries :health :score])
        recurring (reduce (fn [a i]
                            (ag/update-agenda
                             a {:health {:drive (+ 0.5 (* 0.2 (mod i 2)))}
                                :ammo {:drive 0.45}}))
                          (ag/make-agenda {:max-entries 8 :floor 0.05
                                           :decay-rate 0.02 :aging-rate 0.01
                                           :ttl 50 :hysteresis 0.05})
                          (range 220))
        eh (get-in recurring [:entries :health])
        ea (get-in recurring [:entries :ammo])]
    (is (> (double s2) (double s1))
        "aging lifts a waiting concern instead of lowering its score")
    (is (< (double ds2) (double ds1))
        "decay lowers unattended stale concerns")
    (is (some? eh) "recurring health concern survives 220 ticks")
    (is (some? ea) "recurring ammo concern survives 220 ticks")
    (is (not= :expired (:status eh)))
    (is (not= :expired (:status ea)))
    (is (> (double (or (:score eh) 0.0)) 0.0))))

(deftest agenda-resolution-cooldown-and-reopen
  (let [a0 (ag/make-agenda {:hysteresis 0.0 :cooldown 3 :floor 0.01
                            :decay-rate 0.0 :ttl 100})
        a1 (ag/update-agenda a0 {:health {:drive 0.8} :ammo {:drive 0.4}})
        a2 (ag/resolve-concern a1 :health {:healthy true})
        a3 (ag/update-agenda a2 {:health {:drive 0.9} :ammo {:drive 0.4}})
        a4 (ag/update-agenda a3 {:health {:drive 0.9} :ammo {:drive 0.4}})
        a5 (ag/update-agenda a4 {:health {:drive 0.9} :ammo {:drive 0.4}})
        a6 (ag/update-agenda a5 {:health {:drive 0.9} :ammo {:drive 0.4}})]
    (is (= :health (:active a1)))
    (is (nil? (:active a2)))
    (is (= :ammo (:active a3))
        "resolved id stays cooled while another concern promotes")
    (is (= :ammo (:active a5))
        "resolved concern remains cooled through the cooldown window")
    (is (= :health (:active a6))
        "resolved concern can reopen after cooldown expires")))

(deftest agenda-capacity-bounds-and-log-once
  (let [base (ag/make-agenda {:max-entries 3 :floor 0.01 :ttl 3
                              :decay-rate 0.0 :aging-rate 0.0
                              :hysteresis 0.0 :cooldown 0})
        a1 (ag/update-agenda base {:a {:drive 0.9} :b {:drive 0.5}
                                   :c {:drive 0.4} :d {:drive 0.3}
                                   :e {:drive 0.2}})
        active (:active a1)
        a2 (ag/resolve-concern a1 :b {:done true})
        a3 (ag/update-agenda a2 {:a {:drive 0.9} :c {:drive 0.4}
                                 :d {:drive 0.3} :e {:drive 0.2}})
        log-agenda (ag/make-agenda {:max-entries 10 :floor 0.01 :ttl 1
                                    :decay-rate 0.0 :aging-rate 0.0})
        l1 (ag/update-agenda log-agenda {:x {:drive 0.5}})
        l2 (reduce (fn [a _] (ag/update-agenda a {})) l1 (range 8))
        events (filter #(= :x (:id %)) (:log l2))]
    (is (<= (count (:entries a1)) 3))
    (is (= active (:active a1)))
    (is (<= (count (:entries a3)) 3)
        "capacity includes resolved and pending entries")
    (is (= active (:active a3)) "active concern is never evicted")
    (is (contains? (:entries a3) active))
    (is (= 1 (count events))
        "expiry is logged once without re-appending a lingering expired entry")
    (is (= :expired (:status (get-in l2 [:entries :x]))))
    (is (<= (count (:log l2)) 128))))


(deftest agenda-recurring-refresh-preserves-waiting-age
  (let [a0 (ag/make-agenda {:max-entries 4 :floor 0.001 :ttl 100
                            :decay-rate 0.0 :aging-rate 0.1 :aging-cap 2.0
                            :hysteresis 5.0})
        a1 (ag/update-agenda a0 {:health {:drive 0.4 :kind :need}
                                 :ammo {:drive 0.3 :kind :need}})
        a2 (reduce (fn [a _]
                     (ag/update-agenda
                      a {:health {:drive 0.4 :kind :need}
                         :ammo {:drive 0.3 :kind :need}}))
                   a1 (range 10))
        eh (get-in a2 [:entries :health])
        ea (get-in a2 [:entries :ammo])]
    (is (= :health (:active a1)))
    (is (= 1 (long (:age-base-tick ea)))
        "identical recurring refresh preserves pending waiting baseline")
    (is (= 10 (long (:age ea))) "pending concern accumulates waiting age")
    (is (> (double (:score ea)) (double (get-in a1 [:entries :ammo :score])))
        "aging lift is active for recurring pending concerns")
    (is (= 0.4 (double (:score eh)))
        "active incumbent receives no aging lift")
    (is (= 11 (long (:age-base-tick eh)))
        "active age baseline tracks current tick/reset on activation")))


(deftest agenda-field-change-does-not-reset-waiting-age
  (let [a0 (ag/make-agenda {:max-entries 4 :floor 0.001 :ttl 100
                            :decay-rate 0.0 :aging-rate 0.1 :aging-cap 2.0})
        a1 (ag/update-agenda a0 {:ammo {:drive 0.8 :kind :need}
                                 :health {:drive 0.4 :kind :need}})
        a2 (reduce (fn [a i]
                     (ag/update-agenda
                      a {:ammo {:drive 0.8 :kind :need}
                         :health {:drive (+ 0.35 (* 0.01 (mod i 2)))
                                  :kind :need}}))
                   a1 (range 4))
        eh (get-in a2 [:entries :health])]
    (is (= 1 (long (:age-base-tick eh)))
        "changing drive/magnitude values do not reset waiting-since")
    (is (= 4 (long (:age eh))))
    (is (> (double (:score eh)) 0.35))))


(deftest agenda-active-does-not-age-and-challenger-preempts
  (let [a0 (ag/make-agenda {:max-entries 4 :floor 0.001 :ttl 100
                            :decay-rate 0.0 :aging-rate 0.2 :aging-cap 2.0
                            :hysteresis 0.2})
        a1 (ag/update-agenda a0 {:incumbent {:drive 0.5 :kind :need}
                                 :challenger {:drive 0.45 :kind :need}})
        chain (vec (reductions
                    (fn [a _]
                      (ag/update-agenda
                       a {:incumbent {:drive 0.5 :kind :need}
                          :challenger {:drive 0.45 :kind :need}}))
                    a1 (range 10)))
        switched-idx (first (keep-indexed
                             (fn [i a]
                               (when (= :challenger (:active a)) i))
                             chain))
        switched (when switched-idx (nth chain switched-idx))
        pre-chain (if switched-idx (subvec chain 0 switched-idx) chain)
        incumbent-scores (vec (for [a pre-chain]
                                (get-in a [:entries :incumbent :score])))
        before (when switched-idx (nth chain (dec switched-idx)))]
    (is (= :incumbent (:active a1)))
    (is (every? #(approx= 0.5 (double %)) incumbent-scores)
        "active incumbent score never gains aging across refreshed ticks")
    (is (some? switched)
        "urgent challenger preempts active incumbent after hysteresis")
    (is (= :challenger (:active switched)))
    (is (= 3 (:tick switched))
        "pending challenger preempts on the tick its aged score clears active+hysteresis")
    (is (approx= 0.65 (double (get-in before [:entries :challenger :score])))
        "challenger accrued waiting age while incumbent stayed fixed at 0.5")
    (let [inc (get-in switched [:entries :incumbent])]
      (is (= (:tick switched) (long (:age-base-tick inc)))
          "active -> pending resets waiting age baseline")
      (is (zero? (long (:age inc)))))))

(deftest agenda-pending-waiter-ages-and-resets-on-active-transition
  (let [a0 (ag/make-agenda {:max-entries 4 :floor 0.001 :ttl 100
                            :decay-rate 0.0 :aging-rate 0.2 :aging-cap 2.0
                            :hysteresis 0.5})
        step (fn [a]
               (ag/update-agenda
                a {:incumbent {:drive 0.5 :kind :need}
                   :challenger {:drive 0.45 :kind :need}}))
        a1 (step a0)
        a2 (step a1)
        a4 (reduce (fn [a _] (step a)) a2 (range 2))]
    (is (= :incumbent (:active a1)))
    (is (> (double (get-in a2 [:entries :challenger :score])) 0.45)
        "pending waiter gains aging while incumbent is active")
    (is (= :challenger (:active a4)))
    (is (= (:tick a4)
           (long (get-in a4 [:entries :incumbent :age-base-tick])))
        "preempted incumbent starts waiting fresh")))


(deftest agenda-active-below-floor-expires-before-ttl
  (let [a0 (ag/make-agenda {:max-entries 8 :floor 0.1 :ttl 100
                            :hysteresis 0.2 :decay-rate 0.0})
        a1 (ag/update-agenda a0 {:health {:drive 0.5 :kind :health}})
        a2 (ag/update-agenda a1 {:health {:drive 0.05 :kind :health}})
        a3 (ag/update-agenda a2 {:health {:drive 0.05 :kind :health}})]
    (is (= :health (:active a1)))
    (is (= :expired (get-in a2 [:entries :health :status])))
    (is (= :below-floor (get-in a2 [:entries :health :resolution-reason]))
        "active concern below floor expires with below-floor reason")
    (is (nil? (:active a2)))
    (is (= 1 (count (filter #(and (= :health (:id %))
                                  (= :expired (:kind %)))
                            (:log a2))))
        "active below-floor expiry is logged once")
    (is (= 1 (count (filter #(= :expired (:kind %)) (:log a3))))
        "lingering expired concern is not logged again")))

(deftest agenda-deferred-blocked-protected-from-floor-expiry
  (let [a0 (ag/make-agenda {:max-entries 8 :floor 0.1 :ttl 100
                            :hysteresis 10.0 :decay-rate 0.0})
        a1 (ag/update-agenda a0 {:health {:drive 0.5 :kind :health}})
        parked {:id :parked :status :deferred :drive 0.02 :kind :need
                :created-tick 1 :updated-tick 1 :age-base-tick 1}
        blocked {:id :blocked :status :blocked :drive 0.02 :kind :need
                 :created-tick 1 :updated-tick 1 :age-base-tick 1}
        a2 (assoc a1 :entries
                  (assoc (:entries a1) :deferred parked :blocked blocked))
        a3 (ag/update-agenda a2 {})]
    (is (= :deferred (get-in a3 [:entries :deferred :status])))
    (is (= :blocked (get-in a3 [:entries :blocked :status])))))
