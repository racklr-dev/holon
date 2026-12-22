(ns holon.agent.hierarchy-goals
  "Bounded stable goal/option slot registry and sparse block SDR encoding for
  hierarchy DecisionLevels (EDN-safe, deterministic, no RNG)."
  (:require [holon.canonical :as canon]))

(set! *unchecked-math* true)

(defn empty-registry
  [width active-bits]
  {:id->slot {} :slot->id {} :next-slot 0 :archived {}
   :width (long width) :active-bits (long active-bits)})

(defn- stable-hash [id width]
  (let [h (canon/sha256 (canon/canonical-edn id))
        n (reduce (fn [acc ch]
                    (mod (+ (* 31 (long acc)) (int ch)) 2147483647))
                  0 h)]
    (mod n (max 1 (long width)))))

(defn- archive-slot? [reg id]
  (contains? (:archived reg) id))

(defn- allocate-slot [reg id]
  (let [w (long (:width reg 64))
        next-slot (long (:next-slot reg 0))]
    (if (< next-slot w)
      [(-> reg
           (assoc-in [:id->slot id] next-slot)
           (assoc-in [:slot->id next-slot] id)
           (assoc :next-slot (inc next-slot)))
       next-slot]
      [reg (stable-hash id w)])))

(defn ensure-slot
  "Return [registry' slot] for stable goal ID `id`. Active and archived IDs
  keep their slot; new IDs allocate the next slot until the block width is
  full, then use the bounded stable-hash projection without growing state."
  [reg id]
  (cond
    (contains? (:id->slot reg) id)
    [reg (long (get-in reg [:id->slot id]))]
    (archive-slot? reg id)
    [reg (long (get-in reg [:archived id]))]
    :else (allocate-slot reg id)))

(defn archive-id
  "Archive an active goal ID retaining its slot mapping (never reused by a
  different ID since :next-slot stays monotonic)."
  [reg id]
  (if-let [slot (get-in reg [:id->slot id])]
    (-> reg
        (update :id->slot dissoc id)
        (update :slot->id dissoc slot)
        (assoc-in [:archived id] (long slot)))
    reg))

(defn encode-slot-bits
  "Deterministic sparse active-bit vector inside the goal block width for a
  slot: `:goal-active-bits` contiguous bits strided by the active-bit width so
  adjacent slots use disjoint codes while they fit in the block width."
  [reg slot]
  (let [w (max 1 (long (:width reg 64)))
        k (min (long (:active-bits reg 4)) w)
        start (* (long slot) k)]
    (vec (sort (distinct
                (mapv #(mod (+ start (long %)) w) (range k)))))))

(defn ensure-goal-sdr
  "Ensure stable slot for `id` and return [registry' active-bit-vector]."
  [reg id]
  (let [[reg' slot] (ensure-slot reg id)]
    [reg' (encode-slot-bits reg' slot)]))

(defn level-apical-bits
  "Map a level's goal SDR bits into the TM apical input range with a per-level
  offset of level * full goal block width modulo apical-size."
  [registry level bits apical-size]
  (let [w (long apical-size)]
    (if (pos? w)
      (let [bw (max 1 (long (:width registry 64)))
            off (* (long level) bw)]
        (vec (distinct (sort (map #(mod (+ off (long %)) w) bits)))))
      [])))


(defn where-apical-bits
  "Map coarse where-block bits into the spatial apical region after all goal
  blocks. Each level owns a 60-bit resolution-1 where block; the same modulo
  bound as goal blocks applies to the configured apical input width."
  [registry level max-level bits apical-size]
  (let [w (long apical-size)]
    (if (pos? w)
      (let [goal-width (max 1 (long (:width registry 64)))
            base (* (inc (long max-level)) goal-width)
            off (+ base (* (long level) 60))]
        (vec (distinct (sort (map #(mod (+ off (long %)) w) bits)))))
      [])))

(defn recall-apical-bits
  "Map recalled cues into a dedicated slice after all goal and spatial blocks."
  [registry max-level bits apical-size]
  (let [w (long apical-size)]
    (if (pos? w)
      (let [goal-width (max 1 (long (:width registry 64)))
            off (* (inc (long max-level)) (+ goal-width 60))]
        (vec (distinct (sort (map #(mod (+ off (long %)) w) bits)))))
      [])))


(defn archive-retired
  "Archive each old goal ID that is no longer present in new IDs, keeping its
  stable slot mapping in :archived; active IDs keep their slots."
  [reg old-ids new-ids]
  (let [keep (set new-ids)]
    (reduce (fn [r id]
              (if (contains? keep id) r (archive-id r id)))
            reg old-ids)))
