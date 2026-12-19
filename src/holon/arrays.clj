(ns holon.arrays
  "Shared primitive-array and deep-copy helpers for ownership/snapshot
  boundaries. Clojure collections are persistent; primitive arrays are
  mutable, so any snapshot/restore crossing must clone them.")

(def double-array-class (Class/forName "[D"))
(def long-array-class (Class/forName "[J"))
(def int-array-class (Class/forName "[I"))

(defn primitive-array?
  [x]
  (or (instance? double-array-class x)
      (instance? long-array-class x)
      (instance? int-array-class x)))

(defn clone-array
  "Clone one primitive array preserving its component type."
  [x]
  (cond
    (instance? double-array-class x) (aclone ^doubles x)
    (instance? long-array-class x) (aclone ^longs x)
    (instance? int-array-class x) (aclone ^ints x)
    :else x))

(defn clone-value
  "Recursively copy maps/vectors/sets and primitive arrays; other immutable
  values are carried as-is. Used for snapshot/restore isolation."
  [x]
  (cond
    (primitive-array? x) (clone-array x)
    (map? x) (into {} (for [[k v] x] [k (clone-value v)]))
    (vector? x) (mapv clone-value x)
    (list? x) (apply list (map clone-value x))
    (set? x) (set (map clone-value x))
    :else x))

(defn lower-bound
  "First index in sorted prefix [0,n) of `a` whose value is >= x."
  ^long [^longs a ^long n ^long x]
  (loop [lo 0 hi n]
    (if (< lo hi)
      (let [mid (bit-shift-right (+ lo hi) 1)]
        (if (< (aget a mid) x)
          (recur (inc mid) hi)
          (recur lo mid)))
      lo)))

(defn sorted-member?
  "True when x is in sorted prefix [0,n) of `a`."
  [^longs a ^long n ^long x]
  (loop [lo 0 hi (dec n)]
    (if (> lo hi)
      false
      (let [mid (bit-shift-right (+ lo hi) 1)
            v (aget a mid)]
        (cond (= v x) true
              (< v x) (recur (inc mid) hi)
              :else (recur lo (dec mid)))))))
