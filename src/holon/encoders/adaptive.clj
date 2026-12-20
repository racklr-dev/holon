(ns holon.encoders.adaptive
  "Opt-in drift-tolerant sparse encoder for continuous hidden states or
  sensory channels, built on holon.spiking/adaptive-threshold
  (vth = clamp(mean(|x|)/k, 1e-5, 1e4), counts = round(x/vth)).

  The per-frame threshold adapts to mean magnitude so the mean absolute spike
  count tracks k across input-scale drift, while rare large outliers burst
  above the rate. Encoding is deterministic and uses no random state. The
  optional :bits? true output adds bidirectional bitwise spike coding and its
  sparsity; this is a standalone encoder and does not change GLA inner loops
  or any existing spiking defaults."
  (:require [holon.canonical :as canon]
            [holon.spiking :as spk]))

(set! *unchecked-math* true)

(def ^:private double-array-class (Class/forName "[D"))
(def ^:private clamp-min 1e-5)
(def ^:private clamp-max 1e4)

(defn- as-doubles ^doubles [x]
  (let [^doubles a (cond
                     (instance? double-array-class x) x
                     (sequential? x) (double-array (map double x))
                     :else (throw (ex-info "adaptive encoder input must be a double-array or sequence"
                                           {:type (some-> x type)})))
        n (alength a)]
    (loop [i 0]
      (if (< i n)
        (if (canon/finite-number? (aget a i))
          (recur (inc i))
          (throw (ex-info "adaptive encoder input must be finite"
                          {:index i :value (aget a i)})))
        a))))

(defn- active-indices ^longs [^longs counts]
  (let [n (alength counts)]
    (long-array (filter #(not (zero? (aget counts (long %)))) (range n)))))

(defn- count-magnitudes [^longs counts]
  (let [n (alength counts)]
    (loop [i 0 l1 0 mx 0]
      (if (< i n)
        (let [c (aget counts i)
              ac (if (neg? c) (- c) c)]
          (recur (inc i) (+ l1 ac) (if (> ac mx) ac mx)))
        [l1 mx]))))

(defn- count-stats [^longs counts]
  (let [n (alength counts)
        active (active-indices counts)
        [l1 mx] (count-magnitudes counts)]
    {:sparsity (if (pos? n)
                 (- 1.0 (/ (double (alength active)) (double n)))
                 1.0)
     :active active
     :active-count (alength active)
     :l1-count l1
     :max-abs-count mx
     :mean-abs-count (if (pos? n) (/ (double l1) (double n)) 0.0)}))

(defn- error-stats [^doubles x ^longs counts ^double vth]
  (let [n (alength counts)]
    (loop [i 0 mx 0.0 sq 0.0]
      (if (< i n)
        (let [err (- (aget x i) (* (double (aget counts i)) vth))
              ae (Math/abs err)]
          (recur (inc i) (if (> ae mx) ae mx) (+ sq (* err err))))
        {:max-abs-error mx
         :rmse (if (pos? n) (Math/sqrt (/ sq (double n))) 0.0)}))))

(defn- bit-width ^long [^longs counts]
  (let [n (alength counts)
        mx (loop [i 0 m 0]
             (if (< i n)
               (let [c (aget counts i)
                     ac (if (neg? c) (- c) c)]
                 (recur (inc i) (if (> ac m) ac m)))
               m))]
    (loop [v mx bits 0]
      (if (zero? v) (max 1 bits) (recur (quot v 2) (inc bits))))))

(defn- bit-slice ^longs [^longs counts ^long T ^long t]
  (let [n (alength counts)
        weight (bit-shift-left 1 (- T 1 t))
        out (long-array n)]
    (dotimes [i n]
      (let [c (aget counts i)
            ac (if (neg? c) (- c) c)
            bit (if (zero? (bit-and (quot ac weight) 1)) 0 1)]
        (aset out i (if (neg? c) (- bit) bit))))
    out))

(defn- bit-train [^longs counts]
  (let [T (bit-width counts)]
    {:encoding :bitwise :T T :n (alength counts)
     :bidirectional? true :two-complement? false
     :spikes (mapv #(bit-slice counts T %) (range T))}))

(defn- bit-zero-fraction ^double [train]
  (let [n (reduce + 0 (map #(alength ^longs %) (:spikes train)))
        nz (reduce + 0
                  (for [^longs s (:spikes train)]
                    (count (remove zero? (vec s)))))]
    (if (pos? n) (- 1.0 (/ (double nz) (double n))) 1.0)))

(defn- add-bit-output [result ^longs counts]
  (let [train (bit-train counts)]
    (assoc result :spike-train train :bit-sparsity (bit-zero-fraction train))))

(defn- encode* [^double k ^boolean bits? x]
  (let [^doubles xs (as-doubles x)
        {:keys [counts vth]} (spk/adaptive-threshold xs k)
        stats (count-stats counts)
        err (error-stats xs counts vth)
        base {:encoding :adaptive-threshold
              :counts counts
              :n (alength xs)
              :k k
              :vth vth
              :error-bound (* 0.5 vth)
              :burst? (> (double (:max-abs-count stats)) (* 4.0 k))}
        out (merge base stats err)]
    (if bits? (add-bit-output out counts) out)))

(defn make-adaptive-encoder
  "Create an adaptive-threshold sparse encoder. Options: :k (positive finite
  rate target, default 3.0), :bits? (boolean, default false; also produce
  bidirectional bitwise spike output and :bit-sparsity). The returned map has
  :k :bits? :clamp :encode."
  [{:keys [k bits?] :or {k 3.0 bits? false}}]
  (when-not (and (canon/finite-number? k) (pos? (double k)))
    (throw (ex-info "adaptive encoder :k must be positive finite" {:k k})))
  (when-not (boolean? bits?)
    (throw (ex-info "adaptive encoder :bits? must be boolean" {:bits? bits?})))
  {:k (double k)
   :bits? bits?
   :clamp [clamp-min clamp-max]
   :encode (fn [x] (encode* (double k) bits? x))})

(defn encode
  "Encode continuous vector `x` with an encoder from make-adaptive-encoder."
  [encoder x]
  (if-let [f (:encode encoder)]
    (f x)
    (throw (ex-info "encode requires an encoder from make-adaptive-encoder"
                    {:encoder-type (some-> encoder type)}))))

(defn decode
  "Reconstruct continuous values as counts * vth (within half a threshold per
  element for the original input)."
  ^doubles [encoded]
  (let [^longs counts (:counts encoded)
        vth (double (:vth encoded))]
    (when-not (and counts (canon/finite-number? vth))
      (throw (ex-info "decode requires an encoded map with :counts and :vth"
                      {:keys (vec (keys encoded))})))
    (spk/dequantize counts vth)))

(defn diagnostics
  "Scalar diagnostics view without the bulky :counts, :active and
  :spike-train payloads."
  [encoded]
  (dissoc encoded :counts :active :spike-train))
