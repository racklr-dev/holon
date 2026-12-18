(ns bnm-scenario.slice
  "Deterministic newsroom-like daily coded-event slice: tiny volumes, many
  zero days/weeks, coverage gaps, periodic regime shifts, multi-year weekly
  progression and quarterly eves. Pure data shared by the bnm oracle and
  compat drivers."
  (:require [bnm-scenario.util :as u]))

(def countries ["USA" "FRA" "UKR" "RUS"])
(def sectors ["GOV" "MIL" "OPP" "REB"])

(def weeks 119)
(def quarters 8)

(def regime-weeks
  "Weeks with a violence/protest surge (two shifts)."
  #{30 31 32 33 34 35 78 79 80 81 82 83})

(def quiet-weeks
  "Weeks with coverage but no events at all (zero counts)."
  #{20 21 22 58 59 60})

(def gap-weeks
  "Weeks with deliberately short coverage: below/around min-coverage-days."
  {12 #{0}          ; 1 covered day: source below min-coverage-days -> absent
   13 #{0}
   44 #{0 2 4 6}})  ; 4 covered days: counts scaled up

(defn- event-type [r regime?]
  (if regime?
    (cond (< r 0.45) :assault
          (< r 0.72) :protest
          (< r 0.86) :coerce
          (< r 0.94) :threaten
          :else :consult)
    (cond (< r 0.26) :consult
          (< r 0.46) :cooperate
          (< r 0.62) :accuse
          (< r 0.74) :protest
          (< r 0.84) :coerce
          (< r 0.93) :threaten
          :else :assault)))

(defn- one-event [state date week regime?]
  (let [[s1 r1] (u/lcg-next state)
        [s2 r2] (u/lcg-next s1)
        [s3 r3] (u/lcg-next s2)
        [s4 r4] (u/lcg-next s3)
        [s5 r5] (u/lcg-next s4)
        [s6 r6] (u/lcg-next s5)
        [s7 r7] (u/lcg-next s6)
        ;; regime shifts target one conflict dyad/region more strongly
        shift1? (and (>= week 30) (<= week 35))
        shift2? (and (>= week 78) (<= week 83))
        a (if (or shift1? shift2?)
            (if shift1? (if (< r1 0.55) "UKR" "RUS")
                        (if (< r1 0.5) "USA" "FRA"))
            (nth countries (mod (long (* r1 1000.0)) 4)))
        b (if shift1?
            (if (= a "UKR") "RUS" (if (< r2 0.7) "UKR" "FRA"))
            (if shift2?
              (if (= a "USA") "FRA" (if (< r2 0.7) "USA" "UKR"))
              (let [i (mod (+ (mod (long (* r1 1000.0)) 4) 1 (mod (long (* r2 1000.0)) 3)) 4)]
                (nth countries i))))
        sec1 (nth sectors (mod (long (* r3 1000.0)) 4))
        sec2 (nth sectors (mod (long (* r4 1000.0)) 4))
        type (event-type r5 regime?)
        mode (if (= type :threaten) :threaten :did)
        adm (when (and (= a "USA") (< r6 0.2)) "USA.01")
        n (+ 1.0 (if (< r7 0.1) 1.0 0.0))]
    [s7 {:date date :a1 a :s1 sec1 :a2 b :s2 sec2 :adm adm
         :type type :mode mode :n n}]))

(defn- quarter-origin? [week]
  (and (pos? week) (zero? (mod week 13)) (<= week (* 13 quarters))))

(defn- quarter-record? [week]
  (and (>= week 14) (= 1 (mod week 13)) (<= week (+ 14 (* 13 quarters)))))

(defn- checkpoint [week dow day-ops]
  (cond
    (and (quarter-origin? week) (zero? dow))
    (conj day-ops {:op :outlook
                   :opts {:horizon 13 :sims 32 :seed 1}
                   :id (str "outlook-week" week)
                   :save-as (str "q" (quot week 13))})
    (and (quarter-record? week) (zero? dow))
    (conj day-ops {:op :record :id (str "record-week" week)})
    :else day-ops))

(defn ops []
  (let [b0 (* 13 217)
        d0 (* 7 b0)
        config {:structure-opts {:min-country-volume 1.0
                                 :min-dyad-volume 2.0
                                 :min-actor-volume 2.0
                                 :min-pair-volume 3.0
                                 :min-province-volume 2.0
                                 :max-dyads 4 :max-actors 6 :max-pairs 4 :max-provinces 2
                                 :neighbors 2}
                :min-coverage-days 3
                :restructure-every 4}]
    (loop [d 0
           state 987654321
           ops (vec [{:op :create :config config :id "create"}])]
      (if (>= d (* weeks 7))
        ops
        (let [week (quot d 7)
              dow (mod d 7)
              date (u/date-str (+ d0 d))
              gap (get gap-weeks week)
              covered? (cond
                         gap (contains? gap dow)
                         (zero? dow) true
                         :else (not (zero? (mod (+ d 5) 29))))
              quiet? (contains? quiet-weeks week)
              regime? (contains? regime-weeks week)
              day-ops (cond-> []
                        covered? (conj {:op :add-coverage :source "newsroom" :days [date]}))
              n-events (if (and covered? (not quiet?))
                         (let [[_ r] (u/lcg-next state)]
                           (cond
                             regime? (if (< r 0.35) 1 (if (< r 0.85) 2 3))
                             (< r 0.45) 0
                             (< r 0.85) 1
                             :else 2))
                         0)
              [state' events]
              (loop [i 0 st state evs []]
                (if (>= i n-events)
                  [st evs]
                  (let [[st2 e] (one-event st date week regime?)]
                    (recur (inc i) st2 (conj evs e)))))
              day-ops (if (seq events)
                        (conj day-ops {:op :add-events :source "newsroom" :events events})
                        day-ops)
              day-ops (checkpoint week dow day-ops)]
          (recur (inc d) state' (into ops day-ops)))))))

(defn scenario []
  {:name "slice"
   :description "newsroom-like daily tiny-volume slice with gaps, quiet weeks and regime shifts"
   :meta {:start-bin (* 13 217)
          :weeks weeks
          :quarters quarters
          :regime-weeks regime-weeks
          :quiet-weeks quiet-weeks
          :gap-weeks gap-weeks}
   :ops (ops)})
