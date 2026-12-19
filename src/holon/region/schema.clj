(ns holon.region.schema
  "Canonical EDN, SHA-256 digests, and versioned schema descriptors for the
  generic region/decision/calibration modules."
  (:require [clojure.string :as str]))

(set! *unchecked-math* true)

(def schema-version 1)
(def decision-schema
  {:schema-version 1
   :type :inert-decision-head
   :options [:o0 :o1]
   :option-dim 2
   :feature-width 40})

(defn canonical-edn [x]
  (cond
    (nil? x) "nil"
    (boolean? x) (if x "true" "false")
    (number? x) (pr-str x)
    (string? x) (pr-str x)
    (keyword? x) (pr-str x)
    (symbol? x) (pr-str x)
    (char? x) (pr-str x)
    (vector? x) (str "[" (str/join " " (map canonical-edn x)) "]")
    (list? x) (str "(" (str/join " " (map canonical-edn x)) ")")
    (set? x) (str "#{" (str/join " " (sort (map canonical-edn x))) "}")
    (map? x) (str "{"
                  (str/join ", "
                            (for [[k v] (sort-by (comp pr-str key) x)]
                              (str (canonical-edn k) " " (canonical-edn v))))
                  "}")
    :else (pr-str x)))

(def ^:private k256
  [0x428a2f98 0x71374491 0xb5c0fbcf 0xe9b5dba5 0x3956c25b 0x59f111f1 0x923f82a4 0xab1c5ed5
   0xd807aa98 0x12835b01 0x243185be 0x550c7dc3 0x72be5d74 0x80deb1fe 0x9bdc06a7 0xc19bf174
   0xe49b69c1 0xefbe4786 0x0fc19dc6 0x240ca1cc 0x2de92c6f 0x4a7484aa 0x5cb0a9dc 0x76f988da
   0x983e5152 0xa831c66d 0xb00327c8 0xbf597fc7 0xc6e00bf3 0xd5a79147 0x06ca6351 0x14292967
   0x27b70a85 0x2e1b2138 0x4d2c6dfc 0x53380d13 0x650a7354 0x766a0abb 0x81c2c92e 0x92722c85
   0xa2bfe8a1 0xa81a664b 0xc24b8b70 0xc76c51a3 0xd192e819 0xd6990624 0xf40e3585 0x106aa070
   0x19a4c116 0x1e376c08 0x2748774c 0x34b0bcb5 0x391c0cb3 0x4ed8aa4a 0x5b9cca4f 0x682e6ff3
   0x748f82ee 0x78a5636f 0x84c87814 0x8cc70208 0x90befffa 0xa4506ceb 0xbef9a3f7 0xc67178f2])
(def ^:private h0 [0x6a09e667 0xbb67ae85 0x3c6ef372 0xa54ff53a
                   0x510e527f 0x9b05688c 0x1f83d9ab 0x5be0cd19])
(defn- u32 ^long [x] (bit-and (long x) 0xffffffff))
(defn- rotr ^long [^long x ^long n]
  (u32 (bit-or (unsigned-bit-shift-right x n) (bit-shift-left x (- 32 n)))))
(defn- utf8-bytes [s]
  (vec
   (mapcat
    (fn [ch]
      (let [cp (long (int ch))]
        (cond
          (< cp 0x80) [cp]
          (< cp 0x800) [(bit-or 0xc0 (bit-shift-right cp 6))
                        (bit-or 0x80 (bit-and cp 0x3f))]
          (< cp 0x10000) [(bit-or 0xe0 (bit-shift-right cp 12))
                          (bit-or 0x80 (bit-and (bit-shift-right cp 6) 0x3f))
                          (bit-or 0x80 (bit-and cp 0x3f))]
          :else [(bit-or 0xf0 (bit-shift-right cp 18))
                 (bit-or 0x80 (bit-and (bit-shift-right cp 12) 0x3f))
                 (bit-or 0x80 (bit-and (bit-shift-right cp 6) 0x3f))
                 (bit-or 0x80 (bit-and cp 0x3f))])))
    s)))
(defn- pad-bytes [bytes]
  (let [n (count bytes)
        bitlen (* 8 n)
        zeros (mod (- 56 (mod (+ n 1) 64)) 64)]
    (vec (concat bytes [0x80] (repeat zeros 0)
                 (for [shift (range 56 -1 -8)]
                   (bit-and (bit-shift-right bitlen shift) 0xff))))))
(defn- parse-block [chunk]
  (vec (for [j (range 16)]
         (let [o (* 4 j)]
           (bit-or (bit-shift-left (nth chunk o) 24)
                   (bit-shift-left (nth chunk (+ o 1)) 16)
                   (bit-shift-left (nth chunk (+ o 2)) 8)
                   (nth chunk (+ o 3)))))))
(defn- extend-schedule [w0]
  (loop [i 16 ws w0]
    (if (< i 64)
      (let [x (nth ws (- i 15)) y (nth ws (- i 2))
            s0 (bit-xor (rotr x 7) (rotr x 18) (unsigned-bit-shift-right x 3))
            s1 (bit-xor (rotr y 17) (rotr y 19) (unsigned-bit-shift-right y 10))
            v (u32 (+ (nth ws (- i 16)) s0 (nth ws (- i 7)) s1))]
        (recur (inc i) (conj ws v)))
      ws)))
(defn- compress [hs chunk]
  (let [w (extend-schedule (parse-block chunk))
        [a b c d e f g h]
        (loop [i 0 a (nth hs 0) b (nth hs 1) c (nth hs 2) d (nth hs 3)
               e (nth hs 4) f (nth hs 5) g (nth hs 6) h (nth hs 7)]
          (if (< i 64)
            (let [s1 (bit-xor (rotr e 6) (rotr e 11) (rotr e 25))
                  ch (bit-xor (bit-and e f) (bit-and (u32 (bit-not e)) g))
                  t1 (u32 (+ h s1 ch (nth k256 i) (nth w i)))
                  s0 (bit-xor (rotr a 2) (rotr a 13) (rotr a 22))
                  maj (bit-xor (bit-and a b) (bit-and a c) (bit-and b c))
                  t2 (u32 (+ s0 maj))]
              (recur (inc i) (u32 (+ t1 t2)) a b c
                     (u32 (+ d t1)) e f g))
            [a b c d e f g h]))]
    (mapv u32 (map + hs [a b c d e f g h]))))
(defn sha256 [s]
  (let [data (pad-bytes (utf8-bytes s))
        hs (reduce compress h0 (partition 64 data))]
    (apply str (map #(format "%08x" (u32 %)) hs))))

(defn digest [x] (sha256 (canonical-edn x)))
(defn full-equal? [a b] (= (canonical-edn a) (canonical-edn b)))

(defn channel-schema
  "Canonical frozen channel schema map."
  [{:keys [channel-id type K prior support-bins bin-edges source-version feature-encoding]}]
  {:schema-version schema-version
   :channel-id channel-id
   :type type
   :K (long (or K 1))
   :prior (or prior (if (= type :count) {:alpha 1.0 :beta 1.0}
                       (vec (repeat (long (or K 1)) 1.0))))
   :support-bins (or support-bins [{:lo 0 :hi :inf}])
   :bin-edges (vec (or bin-edges []))
   :source-version (or source-version 1)
   :feature-encoding (or feature-encoding {:kind :generic})})

(defn lattice-schema
  "Canonical lattice schema for a region's channels map keyed channel-id."
  [channels]
  {:schema-version schema-version
   :channels (into (sorted-map)
                   (for [[cid node] channels]
                     [cid (channel-schema (assoc (:schema node) :channel-id cid))]))})

(defn lattice-schema-hash [channels]
  (digest (lattice-schema channels)))

(defn decision-schema-hash [] (digest decision-schema))
(defn decision-schema-canonical [] decision-schema)

(defn output-schema [version capacity slot-width]
  {:schema-version schema-version
   :code-space-version (long (or version 1))
   :capacity (long (or capacity 4096))
   :slot-width (long (or slot-width 32))})
(defn output-schema-hash [version capacity slot-width]
  (digest (output-schema version capacity slot-width)))

(defn schema-hashes [state]
  {:lattice (digest (into (sorted-map)
                          (for [[rid r] (:regions state)]
                            [rid (lattice-schema (:channels r))])))
   :decision (decision-schema-hash)
   :output (output-schema-hash (get-in state [:codespace :version] 1)
                               (get-in state [:codespace :capacity] 4096)
                               (get-in state [:codespace :slot-width] 32))})
