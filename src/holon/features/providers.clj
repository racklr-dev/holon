(ns holon.features.providers
  "Opt-in feature providers built from adaptive-threshold sparse encoding or
  GLA hidden outputs. Providers are deterministic maps
  {:source keyword :width positive-int :provide (fn [ctx] result)} where
  result has :source :width :bits (sparse active bit indices) and EDN-safe
  :diagnostics. Consumers project bits into their target feature width with
  collect-features; default-off callers never invoke providers."
  (:require [holon.encoders.adaptive :as ade]))

(set! *unchecked-math* true)

(def ^:private double-array-class (Class/forName "[D"))

(defn- positive-int? [x]
  (and (integer? x) (pos? (long x))))

(defn- default-vector [ctx]
  (let [v (:vector ctx)]
    (cond
      (instance? double-array-class v) (vec v)
      (sequential? v) (vec v)
      :else
      (let [s (get-in ctx [:sensory-observation :scalars])]
        (if (map? s)
          (mapv (fn [[_ x]] (double x)) (sort-by (comp str key) s))
          [])))))

(defn- default-tokens [ctx]
  (vec (or (:tokens ctx) [])))

(defn- train-bits ^longs [train ^long width]
  (let [n (long (:n train))
        spikes (:spikes train)
        bits (for [t (range (long (:T train)))
                   i (range n)
                   :let [^longs row (nth spikes t)]
                   :when (not (zero? (aget row i)))]
               (mod (+ (* (long t) n) (long i)) width))]
    (long-array (sort (distinct bits)))))

(defn- provider-encode [source ^long width encoder vec]
  (let [r (ade/encode encoder vec)
        train (:spike-train r)
        bits (train-bits train width)]
    {:source source
     :width width
     :bits bits
     :diagnostics {:vth (:vth r)
                   :sparsity (:sparsity r)
                   :bit-sparsity (:bit-sparsity r)
                   :active-count (:active-count r)
                   :max-abs-count (:max-abs-count r)
                   :burst? (:burst? r)
                   :n (:n r)}}))

(defn make-adaptive-provider
  "Create a feature provider from adaptive-threshold sparse encoding. Options:
  :width (positive integer target bit width), :k (rate target, default 3.0),
  :vector-fn (maps provider ctx -> continuous vector; default reads :vector
  or sorted :sensory-observation :scalars), :source (default :adaptive).
  Bits are the flattened bidirectional bitwise spike train modulo :width."
  [{:keys [width k vector-fn source] :or {k 3.0 source :adaptive}}]
  (when-not (positive-int? width)
    (throw (ex-info "feature provider :width must be a positive integer" {:width width})))
  (when-not (or (nil? vector-fn) (fn? vector-fn))
    (throw (ex-info "feature provider :vector-fn must be a function" {:vector-fn vector-fn})))
  (let [encoder (ade/make-adaptive-encoder {:k k :bits? true})
        vf (or vector-fn default-vector)
        w (long width)]
    {:source source
     :width w
     :provide (fn [ctx] (provider-encode source w encoder (vf ctx)))}))

(defn make-gla-hidden-provider
  "Create a feature provider from a GLA expert's last hidden output (:o in the
  forward cache) for the token sequence returned by :tokens-fn (default reads
  ctx :tokens). Encodes that hidden vector with the adaptive encoder into
  :width sparse bits. Options: :model, :width, :k (3.0), :tokens-fn,
  :source (default :gla-hidden)."
  [{:keys [model width k tokens-fn source]
    :or {k 3.0 source :gla-hidden tokens-fn default-tokens}}]
  (when-not (and (map? model) (map? (:params model)))
    (throw (ex-info "GLA hidden provider requires a GLA model" {:model model})))
  (when-not (positive-int? width)
    (throw (ex-info "GLA hidden provider :width must be a positive integer" {:width width})))
  (when-not (and (fn? tokens-fn) (keyword? source))
    (throw (ex-info "GLA hidden provider needs :tokens-fn fn and keyword :source" {})))
  (let [encoder (ade/make-adaptive-encoder {:k k :bits? true})
        w (long width)
        fwd (requiring-resolve 'holon.memory.gla/forward)]
    {:source source
     :width w
     :provide (fn [ctx]
                (let [toks (vec (tokens-fn ctx))
                      f (fwd model toks)
                      step (peek (:cache f))
                      hidden (or (:o step) (double-array 0))]
                  (provider-encode source w encoder hidden)))}))

(defn- valid-provider? [p]
  (and (map? p)
       (keyword? (:source p))
       (positive-int? (:width p))
       (fn? (:provide p))))

(defn validate-providers
  "Validate a sequence of provider maps (or nil). Returns nil for nil, else a
  vector of validated providers; throws on malformed entries."
  [providers]
  (cond
    (nil? providers) nil
    (not (sequential? providers))
    (throw (ex-info "feature providers must be a sequence of maps"
                    {:providers providers}))
    :else
    (let [v (vec providers)]
      (when-not (every? valid-provider? v)
        (throw (ex-info "invalid feature provider"
                        {:providers v})))
      v)))

(defn collect-features
  "Run providers on ctx, project their bits mod target-width, and return
  {:width :bits (sorted unique long-array) :sources :diagnostics}."
  [providers ctx target-width]
  (when-not (positive-int? target-width)
    (throw (ex-info "feature provider target width must be positive"
                    {:target-width target-width})))
  (let [w (long target-width)
        results (mapv (fn [p] ((:provide p) ctx)) providers)]
    {:width w
     :bits (long-array
            (sort (distinct (mapcat (fn [r] (map #(mod (long %) w) (vec (:bits r))))
                                    results))))
     :sources (mapv :source results)
     :diagnostics (mapv (fn [r] {:source (:source r)
                                 :width (:width r)
                                 :diagnostics (:diagnostics r)
                                 :bits-count (count (vec (:bits r)))})
                        results)}))

(defn merge-bits
  "Sorted union of two bit sequences/arrays as a fresh long-array."
  [base extra]
  (long-array (sort (distinct (concat (vec base) (vec extra))))))
