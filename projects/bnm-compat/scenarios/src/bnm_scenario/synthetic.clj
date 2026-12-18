(ns bnm-scenario.synthetic
  "Deterministic synthetic daily event/coverage stream scenario for two-phase
  parity testing against bnm.core. The scenario is pure data: both the oracle
  runner on a bnm-only classpath and the compat test consume it."
  (:require [bnm-scenario.util :as u]))

(def countries ["USA" "FRA" "UKR" "RUS"])
(def sectors ["GOV" "MIL" "OPP" "REB"])

(defn- one-event [state date regime?]
  (let [[s1 r1] (u/lcg-next state)
        [s2 r2] (u/lcg-next s1)
        [s3 r3] (u/lcg-next s2)
        [s4 r4] (u/lcg-next s3)
        [s5 r5] (u/lcg-next s4)
        [s6 r6] (u/lcg-next s5)
        [s7 r7] (u/lcg-next s6)
        start (mod (long (* r1 1000.0)) 4)
        a (nth countries start)
        b (nth countries (mod (+ start 1 (mod (long (* r2 1000.0)) 3)) 4))
        sec1 (nth sectors (mod (long (* r3 1000.0)) 4))
        sec2 (nth sectors (mod (long (* r4 1000.0)) 4))
        type (if regime?
               (cond (< r5 0.42) :assault
                     (< r5 0.68) :protest
                     (< r5 0.82) :coerce
                     (< r5 0.92) :threaten
                     :else :consult)
               (cond (< r5 0.24) :consult
                     (< r5 0.42) :cooperate
                     (< r5 0.60) :accuse
                     (< r5 0.72) :protest
                     (< r5 0.82) :coerce
                     (< r5 0.92) :threaten
                     :else :assault))
        mode (if (= type :threaten) :threaten :did)
        adm (when (and (= a "USA") (< r6 0.35)) "USA.01")
        n (+ 1.0 (if (< r7 0.15) 1.0 0.0))]
    [s7 {:date date :a1 a :s1 sec1 :a2 b :s2 sec2 :adm adm
         :type type :mode mode :n n}]))

(defn- day-checkpoints [d day-ops]
  (cond
    (= d 0) (conj day-ops {:op :snapshot :id "after-day0"})
    (= d 27) (conj day-ops {:op :snapshot :id "after-week3" :state? true})
    (= d 41) (conj day-ops {:op :outlook :opts {:horizon 13 :sims 12 :seed 3 :min-rate 0.0}
                            :id "outlook-w6" :save-as "w6"})
    (= d 48) (into day-ops [{:op :save! :id "save-w7" :state? true}
                            {:op :load :id "load-w7" :state? true}])
    (= d 49) (conj day-ops {:op :drivers :node "world" :channel :violence :n 3
                            :id "drivers-w7"})
    (= d 69) (conj day-ops {:op :snapshot :id "after-gap-week" :state? true})
    (= d 82) (conj day-ops {:op :outlook :opts {:horizon 13 :sims 12 :seed 5 :min-rate 0.0}
                            :id "outlook-w11" :save-as "w11"})
    (= d 97) (into day-ops [{:op :save! :id "save-w14"}
                            {:op :load :id "load-w14" :state? true}])
    (= d 111) (conj day-ops {:op :snapshot :id "after-empty-week" :state? true})
    (= d 138) (conj day-ops {:op :restructure :id "restructure-w19" :state? true})
    (= d 175) (conj day-ops {:op :outlook :opts {:horizon 13 :sims 12 :seed 9 :min-rate 0.0}
                             :id "outlook-w25" :save-as "w25"})
    (= d 188) (conj day-ops {:op :record :id "record-w27"})
    :else day-ops))

(defn ops
  "Build the synthetic scenario ops vector."
  []
  (let [b0 (* 13 217)
        d0 (* 7 b0)
        weeks 28
        config {:structure-opts {:min-country-volume 2.0
                                 :min-dyad-volume 2.0
                                 :min-actor-volume 2.0
                                 :min-pair-volume 2.0
                                 :min-province-volume 2.0
                                 :max-dyads 8 :max-actors 8 :max-pairs 8 :max-provinces 8
                                 :neighbors 2}
                :min-coverage-days 3
                :restructure-every 4}]
    (loop [d 0
           state 12345
           ops (vec [{:op :create :config config :id "create" :state? true}])]
      (if (>= d (* weeks 7))
        (conj ops
              {:op :flush-bins :id "flush-final" :state? true}
              {:op :outlook :opts {:horizon 13 :sims 16 :seed 7 :min-rate 0.0}
               :id "outlook-final" :save-as "final"}
              {:op :record :id "record-final"}
              {:op :period-eve? :id "eve-final"}
              {:op :risks :of "final" :kwargs {:channel :violence :n 5} :id "risks-final"}
              {:op :connections :node "world" :channel :violence :n 4 :id "connections-world"}
              {:op :label :ids ["world" "UKR" "UKR:OPP" "UKR.12" "USA|FRA"] :id "labels"}
              {:op :drivers :node "world" :channel :violence :n 4 :id "drivers-final"})
        (let [week (quot d 7)
              dow (mod d 7)
              date (u/date-str (+ d0 d))
              covered? (cond
                         (= week 15) false
                         (= week 9) (contains? #{0 3} dow)
                         (= week 10) (contains? #{0 2 4 6} dow)
                         (zero? (mod (+ d 4) 17)) false
                         :else true)
              regime? (and (>= week 12) (<= week 14))
              empty-week? (= week 15)
              day-ops
              (cond-> []
                (and covered? (not empty-week?))
                (conj {:op :add-coverage :source "newsroom" :days [date]})
                (and covered? (= d 25))
                (conj {:op :add-coverage :source "newsroom" :days [date]})
                (and (= week 5) (= dow 5))
                (conj {:op :add-events :source "newsroom"
                       :events [{:date (u/date-str (+ d0 (- d dow) 6))
                                 :a1 "USA" :s1 "GOV" :a2 "FRA" :s2 "MIL"
                                 :type :assault :mode :did :n 1.0}]})
                (= d 34)
                (conj {:op :add-events :source "newsroom"
                       :events [{:date (u/date-str (+ d0 2))
                                 :a1 "UKR" :s1 "MIL" :a2 "RUS" :s2 "MIL"
                                 :type :assault :mode :did :n 5.0}]})
                (= d 40)
                (conj {:op :add-events :source "newsroom"
                       :events [{:date date :a1 nil :s1 "GOV" :a2 "FRA" :s2 "GOV"
                                 :type :consult :mode :did :n 1.0}]}))]
          (if empty-week?
            (recur (inc d) state (into ops day-ops))
            (let [n-events (if covered? (if (zero? (mod d 3)) 2 1) 0)
                  [state' events]
                  (loop [i 0 st state evs []]
                    (if (>= i n-events)
                      [st evs]
                      (let [[st1 u1] (u/lcg-next st)]
                        (if (and (= i 0) (< u1 0.35))
                          (recur (inc i) st1 evs)
                          (let [[st2 e] (one-event st1 date regime?)]
                            (recur (inc i) st2 (conj evs e)))))))
                  day-ops (if (seq events)
                            (conj day-ops {:op :add-events :source "newsroom"
                                           :events events})
                            day-ops)
                  day-ops (day-checkpoints d day-ops)]
              (recur (inc d) state' (into ops day-ops)))))))))

(def scenario
  {:name "synthetic"
   :description "daily weekly-bin events/coverage/restructure/outlook/save-load parity"
   :ops (ops)})
