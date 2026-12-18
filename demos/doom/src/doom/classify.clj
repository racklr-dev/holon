(ns doom.classify
  "Data-driven game-loop classification for the Doom adapter: ViZDoom
  labels/objects/variables -> generic agent observation (items, scalar
  channels, need values, events, phase, targets). All Doom-specific tables
  and SDR item codes live here, outside the engine."
  (:require [clojure.string :as str]
            [doom.conv :as conv]
            [doom.pixels :as pixels]))

(def entity-table
  "Data-driven entity categories and weights. Names not listed fall back to
  pattern rules; scenarios may override via :entity-table."
  {"Cacodemon" {:category :enemy :danger 0.9}
   "Demon" {:category :enemy :danger 0.75}
   "MarineChainsawVzd" {:category :enemy :danger 0.65}
   "Zombieman" {:category :enemy :danger 0.5}
   "ShotgunGuy" {:category :enemy :danger 0.6}
   "ChaingunGuy" {:category :enemy :danger 0.7}
   "Imp" {:category :enemy :danger 0.6}
   "Revenant" {:category :enemy :danger 0.8}
   "HellKnight" {:category :enemy :danger 0.85}
   "BaronOfHell" {:category :enemy :danger 0.95}
   "Arachnotron" {:category :enemy :danger 0.8}
   "Mancubus" {:category :enemy :danger 0.85}
   "Cyberdemon" {:category :enemy :danger 1.0}
   "SpiderMastermind" {:category :enemy :danger 1.0}
   "LostSoul" {:category :enemy :danger 0.55}
   "PainElemental" {:category :enemy :danger 0.7}
   "Archvile" {:category :enemy :danger 0.9}
   "Medikit" {:category :health :value 25.0}
   "Stimpack" {:category :health :value 10.0}
   "HealthBonus" {:category :health :value 1.0}
   "Soulsphere" {:category :health :value 100.0}
   "Megasphere" {:category :health :value 200.0}
   "GreenArmor" {:category :armor :value 100.0}
   "BlueArmor" {:category :armor :value 200.0}
   "ArmorBonus" {:category :armor :value 1.0}
   "Clip" {:category :ammo :value 10.0}
   "ClipBox" {:category :ammo :value 50.0}
   "BoxOfAmmo" {:category :ammo :value 50.0}
   "Shell" {:category :ammo :value 4.0}
   "ShellBox" {:category :ammo :value 20.0}
   "RocketAmmo" {:category :ammo :value 1.0}
   "BoxOfRockets" {:category :ammo :value 5.0}
   "Cell" {:category :ammo :value 20.0}
   "CellPack" {:category :ammo :value 100.0}
   "Shotgun" {:category :weapon :value 1.0}
   "Chaingun" {:category :weapon :value 1.0}
   "RocketLauncher" {:category :weapon :value 1.0}
   "PlasmaRifle" {:category :weapon :value 1.0}
   "BFG9000" {:category :weapon :value 1.0}
   "Chainsaw" {:category :weapon :value 1.0}
   "BulletPuff" {:category :effect}
   "Blood" {:category :effect}
   "DoomPlayer" {:category :self}
   "Fireball" {:category :projectile :danger 0.8}
   "Rocket" {:category :projectile :danger 0.9}
   "PlasmaBall" {:category :projectile :danger 0.8}
   "BFGShot" {:category :projectile :danger 1.0}})

(def categories
  [:enemy :health :armor :ammo :weapon :projectile :item :key :effect :self :other])
(def sectors [:left :center :right :behind])
(def distances [:near :mid :far])

(defn entity-info
  [name config]
  (let [tbl (merge entity-table (:entity-table config))
        nm (str name)]
    (or (get tbl nm)
        (cond
          (re-find #"(?i)player" nm) {:category :self}
          (re-find #"(?i)puff|blood|effect|decoration" nm) {:category :effect}
          (re-find #"(?i)medikit|stimpack|health|soulsphere|megasphere" nm) {:category :health :value 10.0}
          (re-find #"(?i)armor|bonusarmor" nm) {:category :armor :value 25.0}
          (re-find #"(?i)clip|ammo|shell|rocket|cell|box" nm) {:category :ammo :value 10.0}
          (re-find #"(?i)shotgun|chaingun|launcher|plasma|bfg|chainsaw" nm) {:category :weapon :value 1.0}
          (re-find #"(?i)demon|imp|zombie|marine|caco|baron|knight|revenant|arachnotron|mancubus|cyber|spider|lost|pain|archvile" nm) {:category :enemy :danger 0.6}
          :else {:category :other}))))

;; --- deterministic item SDR codes: class/sector/distance component bits --------------------

(defn- component-bits [idx base]
  (mapv #(+ base (* idx 8) %) [0 2 4 6]))

(defn item-code
  "Sorted long-array code for an item class × sector × distance, built from
  disjoint component bit blocks so items sharing attributes overlap."
  [category sector distance]
  (let [ci (max 0 (.indexOf ^java.util.List (vec categories) category))
        si (max 0 (.indexOf ^java.util.List (vec sectors) sector))
        di (max 0 (.indexOf ^java.util.List (vec distances) distance))
        bits (sort (distinct (concat (component-bits ci 0)
                                     (component-bits si 88)
                                     (component-bits di 128))))]
    (long-array bits)))

;; --- geometry and classification ------------------------------------------------------------

(defn- center [x y w h] [(+ (double x) (/ (double w) 2.0))
                         (+ (double y) (/ (double h) 2.0))])

(defn- sector-of-dx [dx width threshold]
  (let [nx (/ dx (max 1.0 (/ (double width) 2.0)))
        t (double threshold)]
    (cond (< nx (- t)) :left
          (> nx t) :right
          :else :center)))

(defn- dist-of-size [w h thresholds]
  (let [[near mid] thresholds
        s (max (double w) (double h))]
    (cond (>= s (double near)) :near
          (>= s (double mid)) :mid
          :else :far)))

(defn project-state
  "Classify one raw sidecar state into entities with category, sector,
  distance and screen bearing. Pure and offline-testable."
  [raw config]
  (let [labels (:labels raw [])
        width (double (or (:screen-width config) 320))
        height (double (or (:screen-height config) 240))
        thresholds (or (:distance-thresholds config) [30.0 16.0])
        sector-threshold (double (or (:sector-threshold config) 0.15))
        player (first (filter #(= :self (:category (entity-info (:name %) config))) labels))
        [px _] (if player
                 (center (:x player) (:y player) (:w player) (:h player))
                 [(/ width 2.0) (/ height 2.0)])
        entities
        (vec (keep (fn [{:keys [name x y w h]}]
                     (let [info (entity-info name config)
                           cat (:category info)
                           [cx cy] (center x y w h)
                           dx (- cx px)
                           sector (sector-of-dx dx width sector-threshold)
                           dist (dist-of-size w h thresholds)
                           bearing (max -1.0 (min 1.0 (/ dx (/ width 2.0))))]
                       (when-not (#{:self :effect} cat)
                         {:name name :category cat :sector sector :distance dist
                          :bearing bearing :x x :y y :w w :h h
                          :salience (double (or (:danger info) 1.0))})))
                   labels))
        counts (frequencies (map :category entities))
        object-enemies (count (filter #(= :enemy (:category (entity-info (:name %) config)))
                                      (:objects raw [])))
        order-near-far (fn [entities]
                         (sort-by (fn [e]
                                    [({"near" 0 "mid" 1 "far" 2}
                                      (name (:distance e)) 3)
                                     (Math/abs (double (:bearing e)))])
                                  entities))
        enemies (order-near-far (filter #(= :enemy (:category %)) entities))
        nearest-enemy (first enemies)
        nearest-by (fn [cat]
                     (first (order-near-far
                             (filter #(= cat (:category %)) entities))))]
    {:entities entities
     :counts counts
     :object-enemies object-enemies
     :enemies enemies
     :nearest-enemy nearest-enemy
     :nearest-health (nearest-by :health)
     :nearest-ammo (nearest-by :ammo)}))

(def ^:private base-salience
  {:enemy 1.0 :health 0.9 :armor 0.75 :ammo 0.75 :weapon 0.5
   :projectile 1.0 :item 0.5 :key 0.6 :other 0.15})
(def ^:private dist-weight {:near 1.0 :mid 0.7 :far 0.4})

(defn items-for
  [projection config]
  (into {}
        (for [{:keys [category sector distance salience]} (:entities projection)
              :let [cat category
                    id (keyword (str (name cat) "-" (name sector) "-" (name distance)))
                    base (or (base-salience cat) 0.2)
                    sal (* base (double (or salience 1.0))
                           (double (get dist-weight distance 0.4)))]]
          [id {:code (item-code cat sector distance)
               :category cat :sector sector :distance distance
               :salience sal :novelty 1.0}])))

(defn- var-num [vars k]
  (when k (let [v (get vars k)] (when (some? v) (double v)))))

(defn scalars-for
  [raw projection config]
  (let [vars (:vars raw {})
        health-var (:health-var config :health)
        ammo-var (:ammo-var config :ammo2)
        ammo-max (double (or (:ammo-max config) 50.0))
        health (or (var-num vars health-var) 100.0)
        ammo (or (var-num vars ammo-var) ammo-max)
        ammo-frac (max 0.0 (min 1.5 (/ ammo ammo-max)))
        kills (or (var-num vars :killcount) 0.0)
        enemy-count (if-let [initial (:single-enemy-count config)]
                      (max 0 (long (- (long initial) (long kills))))
                      (max (count (:enemies projection))
                           (long (:object-enemies projection 0))))
        nearest (:nearest-enemy projection)
        prox (case (:distance nearest)
               :near 1.0 :mid 0.5 :far 0.15 0.0)
        aim-error (if nearest
                    (Math/abs (double (:bearing nearest)))
                    (if (pos? (long enemy-count)) 1.0 0.0))]
    {:health health :ammo ammo :ammo-frac ammo-frac
     :threat enemy-count :enemy-prox prox
     :aim-error aim-error
     :hits (or (var-num vars :hitcount) 0.0)
     :kills kills
     :damage (or (var-num vars :damagecount) 0.0)
     :nearest-enemy-dist (case (:distance nearest)
                           :near 0.0 :mid 0.5 :far 1.0 1.0)}))

(defn need-values-for
  [scalars config]
  (cond-> {:health (double (:health scalars))
           :ammo (double (:ammo-frac scalars))
           :threat (double (:threat scalars))
           :aim (double (:aim-error scalars 0.0))}
    (:additional-need-values config)
    (merge (:additional-need-values config))))

(defn phase-for
  [scalars]
  (cond (< (double (:health scalars 100.0)) 30.0) :retreat
        (pos? (long (:threat scalars 0))) :combat
        :else :explore))

(defn targets-for
  [projection]
  {:enemy-bearing (some-> (:nearest-enemy projection) :bearing)
   :enemy-sector (some-> (:nearest-enemy projection) :sector)
   :enemy-distance (some-> (:nearest-enemy projection) :distance)
   :health-bearing (some-> (:nearest-health projection) :bearing)
   :health-sector (some-> (:nearest-health projection) :sector)
   :ammo-bearing (some-> (:nearest-ammo projection) :bearing)
   :ammo-sector (some-> (:nearest-ammo projection) :sector)
   :enemy-count (count (:enemies projection))})

(defn detect-events
  "Compare classified observations to emit generic outcome events."
  [prev cur]
  (let [ps (:scalars prev {})
        cs (:scalars cur {})
        events (transient #{})]
    (when (nil? prev) (conj! events :episode-start))
    (when (and (some? (:health ps)) (some? (:health cs)))
      (let [dh (- (double (:health cs)) (double (:health ps)))]
        (cond (< dh -0.5) (conj! events :damage-taken)
              (> dh 0.5) (conj! events :health-pickup))))
    (when (and (some? (:ammo ps)) (some? (:ammo cs)))
      (let [da (- (double (:ammo cs)) (double (:ammo ps)))]
        (cond (< da -0.001) (conj! events :shot)
              (> da 0.001) (conj! events :ammo-pickup))))
    (when (and (some? (:threat ps)) (> (long (:threat cs 0)) (long (:threat ps 0))))
      (conj! events :enemy-sighted))
    (when (and (some? (:threat ps)) (< (long (:threat cs 0)) (long (:threat ps 0))))
      (conj! events :enemy-lost))
    (when (> (double (:hits cs 0.0)) (double (:hits ps 0.0)))
      (conj! events :hit))
    (when (> (double (:kills cs 0.0)) (double (:kills ps 0.0)))
      (conj! events :kill))
    (when (> (double (:damage cs 0.0)) (double (:damage ps 0.0)))
      (conj! events :damage-dealt))
    (when (= :death (:done-reason cur))
      (conj! events :death))
    (persistent! events)))

(defn observe
  "Raw sidecar state -> generic agent observation. `prev` is the previous
  observation (for event deltas), or nil on reset. A kill delta removes the
  killed enemy from threat on the same step so drive reduction lines up with
  the hit/kill event; termination alone never fabricates an enemy-lost drop."
  ([raw config] (observe raw config nil))
  ([raw config prev]
   (let [projection (project-state raw config)
         scalars-base (scalars-for raw projection config)
         pixels? (boolean (:pixels-only config))
         pixel-encoder (when pixels? (:pixel-encoder config))
         conv? (contains? #{:conv :randproj :nopool} pixel-encoder)
         grid (:grid raw)
         conv-res (when conv?
                    (conv/encode-grid grid (:grid prev)
                                      {:encoder pixel-encoder}))
         conv-targets (when conv-res (:targets conv-res))
         scalars0 (if conv?
                    (let [t (long (:threat conv-targets))
                          b (double (:enemy-bearing conv-targets))
                          prox (double (:enemy-prox conv-targets))]
                      (assoc scalars-base
                             :threat t
                             :enemy-prox prox
                             :aim-error (if (pos? t) (Math/abs b) 0.0)))
                    scalars-base)
         items (cond
                 conv? (:items conv-res)
                 pixels? (pixels/items-for raw config scalars-base (:tiles prev))
                 :else (items-for projection config))
         done? (boolean (:done raw false))
         kill-delta (if prev
                      (max 0.0 (- (double (:kills scalars0 0.0))
                                  (double (get-in prev [:scalars :kills] 0.0))))
                      0.0)
         threat0 (long (:threat scalars0 0))
         prev-threat (when prev (long (get-in prev [:scalars :threat] threat0)))
         threat (cond
                  done? (if (pos? kill-delta)
                          (max 0 (long (- (or prev-threat threat0) kill-delta)))
                          (long (or prev-threat threat0)))
                  (pos? kill-delta)
                  (if (and prev-threat (< threat0 prev-threat))
                    threat0
                    (max 0 (long (- (or prev-threat threat0) kill-delta))))
                  :else threat0)
         threat-changed? (not= threat threat0)
         scalars (if threat-changed?
                   (assoc scalars0
                          :threat threat
                          :enemy-prox (if (zero? threat) 0.0 (:enemy-prox scalars0))
                          :aim-error (if (zero? threat) 0.0 (:aim-error scalars0)))
                   scalars0)
         targets
         (if conv?
           (let [final-t (long (:threat scalars 0))
                 b (double (:enemy-bearing conv-targets))
                 thr (double (or (:sector-threshold config) 0.15))
                 sector (cond (< b (- thr)) :left
                              (> b thr) :right
                              :else :center)
                 band (:strongest-band conv-targets)
                 dist (when (some? band)
                        (case (long band) 0 :near 1 :mid 2 :mid 3 :far nil))]
             (merge (targets-for projection)
                    {:enemy-bearing (when (pos? final-t) b)
                     :enemy-sector (when (pos? final-t) sector)
                     :enemy-distance (when (pos? final-t) dist)
                     :enemy-count final-t}))
           (targets-for projection))
         base0 {:items items
                :scalars scalars
                :need-values (need-values-for scalars config)
                :phase (phase-for scalars)
                :targets targets
                :tiles (:tiles raw)
                :tics (:tics raw 0)
                :raw-vars (:vars raw {})
                :done-reason (:done_reason raw)}
         base0 (cond-> base0 conv? (assoc :grid grid))
         events (detect-events prev base0)]
     (assoc base0 :events events))))

(defn record-observation
  "Plain EDN-friendly summary of the previous observation kept for event
  deltas (avoid retaining item maps/arrays)."
  [obs]
  (when obs
    (select-keys obs [:scalars :need-values :phase :targets :events :done-reason
                      :tiles :grid])))
