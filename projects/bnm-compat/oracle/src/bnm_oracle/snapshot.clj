(ns bnm-oracle.snapshot
  "Build a small synthetic legacy bnm format-3 snapshot on a bnm-only
  classpath and write its committed fixture and expectation artifact:
  deep model fields, exact forecast samples, outlook/record/drivers and a
  continuation scenario after load."
  (:require [bnm-scenario.interp :as interp]
            [bnm-scenario.util :as u]
            [bnm.core :as bnm]
            [bnm.geo :as geo]
            [bnm.model :as model]
            [bnm.store :as store]))

(def countries ["USA" "FRA" "UKR" "RUS"])
(def sectors ["GOV" "MIL" "OPP" "REB"])

(def b0 (* 13 217))
(def d0 (* 7 b0))

(def config
  {:structure-opts {:min-country-volume 1.0
                    :min-dyad-volume 2.0
                    :min-actor-volume 1000.0
                    :min-pair-volume 1000.0
                    :min-province-volume 1000.0
                    :max-dyads 2 :max-actors 0 :max-pairs 0 :max-provinces 0
                    :neighbors 2}
   :min-coverage-days 3
   :restructure-every 4})

(defn- one-event [state date week]
  (let [[s1 r1] (u/lcg-next state)
        [s2 r2] (u/lcg-next s1)
        [s3 r3] (u/lcg-next s2)
        [s4 r4] (u/lcg-next s3)
        [s5 r5] (u/lcg-next s4)
        [s6 r6] (u/lcg-next s5)
        a (nth countries (mod (long (* r1 1000.0)) 4))
        b (nth countries (mod (+ (mod (long (* r1 1000.0)) 4) 1
                                 (mod (long (* r2 1000.0)) 3)) 4))
        sec1 (nth sectors (mod (long (* r3 1000.0)) 4))
        sec2 (nth sectors (mod (long (* r4 1000.0)) 4))
        regime? (and (>= week 10) (<= week 13))
        type (if regime?
               (cond (< r5 0.45) :assault
                     (< r5 0.7) :protest
                     (< r5 0.85) :coerce
                     :else :consult)
               (cond (< r5 0.28) :consult
                     (< r5 0.48) :cooperate
                     (< r5 0.62) :accuse
                     (< r5 0.74) :protest
                     (< r5 0.84) :coerce
                     (< r5 0.93) :threaten
                     :else :assault))
        n (+ 1.0 (if (< r6 0.1) 1.0 0.0))]
    [s6 {:date date :a1 a :s1 sec1 :a2 b :s2 sec2 :adm nil
         :type type :mode (if (= type :threaten) :threaten :did) :n n}]))

(defn build-model []
  (let [weeks 28]
    (loop [d 0
           state 246813579
           m (bnm/create config)]
      (if (>= d (* weeks 7))
        m
        (let [week (quot d 7)
              dow (mod d 7)
              date (u/date-str (+ d0 d))
              covered? (not (and (= week 7) (>= dow 5)))
              m (if covered? (bnm/add-coverage m "newsroom" [date]) m)
              n-events (if covered?
                         (let [[_ r] (u/lcg-next state)]
                           (if (and (>= week 10) (<= week 13))
                             (if (< r 0.3) 1 (if (< r 0.8) 2 3))
                             (if (< r 0.5) 0 (if (< r 0.88) 1 2))))
                         0)
              [state' events]
              (loop [i 0 st state evs []]
                (if (>= i n-events)
                  [st evs]
                  (let [[st2 e] (one-event st date week)]
                    (recur (inc i) st2 (conj evs e)))))]
          (recur (inc d) state' (if (seq events)
                                  (bnm/add-events m "newsroom" events)
                                  m)))))))

(defn continuation-ops []
  (let [dates (mapv #(u/date-str (+ d0 28 7 %)) (range 4))
        events [{:date (nth dates 0) :a1 "USA" :s1 "GOV" :a2 "FRA" :s2 "MIL"
                 :type :assault :mode :did :n 2.0}
                {:date (nth dates 1) :a1 "UKR" :s1 "MIL" :a2 "RUS" :s2 "REB"
                 :type :protest :mode :did :n 1.0}
                {:date (nth dates 2) :a1 "FRA" :s1 "OPP" :a2 "USA" :s2 "GOV"
                 :type :accuse :mode :did :n 1.0}
                {:date (nth dates 3) :a1 "RUS" :s1 "GOV" :a2 "UKR" :s2 "GOV"
                 :type :assault :mode :did :n 3.0}]]
    [{:op :load :id "load"}
     {:op :add-coverage :source "newsroom" :days dates}
     {:op :add-events :source "newsroom" :events events}
     {:op :flush-bins :id "flush" :state? true}
     {:op :outlook :opts {:horizon 13 :sims 16 :seed 11 :min-rate 0.0}
      :id "outlook-cont" :save-as "cont"}
     {:op :record :id "record-cont"}]))

(defn forecast-samples [mdl horizon sims seed]
  (let [fc (model/forecast mdl {:horizon horizon :sims sims :seed seed})
        ids (:ids fc)
        chs [:verbal-coop :material-coop :verbal-conflict
             :protest :coercion :violence]]
    (into {}
          (for [[i id] (map-indexed vector ids)]
            [id (into {}
                      (for [c (range model/C)
                            :let [ch (nth chs c)]]
                        [ch (vec (for [s (range sims)]
                                   (model/total fc i s c)))]))]))))

(defn run! [fixture-path expected-path]
  (let [mdl (build-model)
        fs (store/file-store fixture-path)
        _ (store/write-file mdl fixture-path)
        loaded (bnm/load (store/file-store fixture-path))
        ids (mapv :id (:nodes loaded))
        country (first (filter #(geo/country? %) ids))
        driver-queries [["world" :violence 10] [country :protest 10]]
        drivers (into {}
                      (for [[id ch n] driver-queries]
                        [[id ch n] (bnm/drivers (store/file-store fixture-path) id ch :n n)]))
        cont-ops (continuation-ops)
        cont-artifact (interp/run {:name "snapshot-continuation" :ops cont-ops}
                                  (store/file-store fixture-path))
        artifact {:scenario "synthetic-seed"
                  :snapshot (interp/model-snapshot loaded)
                  :snapshot-bin (:bin loaded)
                  :forecast-opts {:horizon 13 :sims 16 :seed 7}
                  :forecast-samples (forecast-samples loaded 13 16 7)
                  :outlook-opts {:horizon 13 :sims 24 :seed 5 :min-rate 0.0}
                  :outlook (bnm/outlook loaded {:horizon 13 :sims 24 :seed 5 :min-rate 0.0})
                  :record (bnm/record loaded)
                  :driver-queries driver-queries
                  :drivers drivers
                  :continuation-ops cont-ops
                  :continuation cont-artifact}]
    (interp/write-artifact! expected-path artifact)
    (println "wrote" fixture-path "and" expected-path
             "nodes" (count (:nodes mdl))
             "bin" (:bin loaded))))
