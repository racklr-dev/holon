(ns holon.memory.gla
  "A tiny trainable Gated Linear Attention (GLA) block, the gradient-trained
  side of the compressed-memory expert (SpikingBrain eqs. 10-11):

      q_t, k_t, v_t, z_t = W_q e_t, W_k e_t, W_v e_t, W_g e_t + b_g
      g_t = sigmoid(z_t)
      S_t[j,l] = g_t[j] * S_{t-1}[j,l] + k_t[j] * v_t[l]       (dk x dv state)
      o_t[l]   = sum_j q_t[j] * S_t[j,l]
      logits_t = W_o o_t + b_o

  e_t is a token embedding row, o_t predicts token t+1. Forward and backward
  are hand-written loops (no autograd) and gradient-checked against finite
  differences in the tests. Parameters are flat double-arrays updated in
  place; Adam state lives alongside them. Sequence length is unlimited
  (BPTT over the sequence given); the state is constant-size, independent of
  length. This is the gradient glue of the proposal, not the main learner:
  it stays small and is always compared against the local-learning path."
  (:require [holon.rng :as rng]
            [holon.spiking :as spk]))

(set! *unchecked-math* true)

(defn- zeros ^doubles [^long n] (double-array n))

(defn- fill-uniform! ^doubles [^doubles a ^double scale ^longs r]
  (dotimes [i (alength a)]
    (aset a i (* scale (- (* 2.0 (rng/next-double! r)) 1.0))))
  a)

(defn init-model
  "Create a GLA language model. Options: :vocab :d-in :d-k :d-v :seed."
  [{:keys [vocab d-in d-k d-v seed]
    :or {vocab 8 d-in 8 d-k 6 d-v 4 seed 42}}]
  (let [r (rng/make-rng seed)
        V (long vocab) di (long d-in) dk (long d-k) dv (long d-v)
        sc-in (/ 1.0 (Math/sqrt (double di)))
        sc-o (/ 1.0 (Math/sqrt (double dv)))
        params {:E (fill-uniform! (zeros (* V di)) 0.3 r)
                :Wq (fill-uniform! (zeros (* dk di)) sc-in r)
                :Wk (fill-uniform! (zeros (* dk di)) sc-in r)
                :Wv (fill-uniform! (zeros (* dv di)) sc-in r)
                :Wg (fill-uniform! (zeros (* dk di)) sc-in r)
                :bg (zeros dk)
                :Wo (fill-uniform! (zeros (* V dv)) sc-o r)
                :bo (zeros V)}]
    {:vocab V :d-in di :d-k dk :d-v dv :params params
     :opt (into {} (for [k (keys params)]
                     [k {:m (zeros (alength ^doubles (get params k)))
                         :v (zeros (alength ^doubles (get params k)))}]))
     :step 0}))

(defn- sigmoid ^double [^double x]
  (if (>= x 0.0)
    (/ 1.0 (+ 1.0 (Math/exp (- x))))
    (let [e (Math/exp x)] (/ e (+ 1.0 e)))))

(defn- softmax ^doubles [^doubles z]
  (let [n (alength z)
        mx (loop [i 0 m (- (Double/MAX_VALUE))]
             (if (< i n) (recur (inc i) (Math/max (double m) (aget z i))) m))
        out (double-array n)
        total (loop [i 0 s 0.0]
                (if (< i n)
                  (let [e (Math/exp (- (aget z i) mx))]
                    (aset out i e)
                    (recur (inc i) (+ s e)))
                  s))]
    (dotimes [i n] (aset out i (/ (aget out i) total)))
    out))

(defn forward
  "Forward pass over a token sequence. Returns {:cache :loss :n-pred
  :final-state} where :loss is the mean cross-entropy on next-token
  predictions (t -> t+1) over the sequence."
  [{:keys [vocab d-in d-k d-v params]} tokens]
  (let [V (long vocab) di (long d-in) dk (long d-k) dv (long d-v)
        toks (if (instance? (Class/forName "[J") tokens) tokens (long-array (map long tokens)))
        T (alength toks)
        ^doubles E (:E params) ^doubles Wq (:Wq params) ^doubles Wk (:Wk params)
        ^doubles Wv (:Wv params) ^doubles Wg (:Wg params) ^doubles bg (:bg params)
        ^doubles Wo (:Wo params) ^doubles bo (:bo params)
        S (zeros (* dk dv))
        cache (transient [])
        loss (loop [t 0 loss 0.0]
               (if (< t T)
                 (let [tok (aget toks t)
                       e (double-array di)
                       _ (System/arraycopy E (* tok di) e 0 di)
                       q (double-array dk) kk (double-array dk) v (double-array dv)
                       z (double-array dk) g (double-array dk)]
                   (dotimes [j dk]
                     (let [off (* (long j) di)]
                       (loop [i 0 aq 0.0 ak 0.0 aw 0.0]
                         (if (< i di)
                           (let [ei (aget e i)]
                             (recur (inc i)
                                    (+ aq (* (aget Wq (+ off i)) ei))
                                    (+ ak (* (aget Wk (+ off i)) ei))
                                    (+ aw (* (aget Wg (+ off i)) ei))))
                           (do
                             (aset q j aq)
                             (aset kk j ak)
                             (aset z j (+ aw (aget bg j)))
                             (aset g j (sigmoid (+ aw (aget bg j)))))))))
                   (dotimes [l dv]
                     (let [off (* (long l) di)]
                       (loop [i 0 av 0.0]
                         (if (< i di)
                           (recur (inc i) (+ av (* (aget Wv (+ off i)) (aget e i))))
                           (aset v l av)))))
                   (let [Snew (zeros (* dk dv))]
                     (dotimes [j dk]
                       (let [gj (aget g j) kj (aget kk j) off (* (long j) dv)]
                         (dotimes [l dv]
                           (aset Snew (+ off l)
                                 (+ (* gj (aget S (+ off l))) (* kj (aget v l)))))))
                     (let [o (double-array dv)]
                       (dotimes [l dv]
                         (loop [j 0 acc 0.0]
                           (if (< j dk)
                             (recur (inc j) (+ acc (* (aget q j) (aget Snew (+ (* (long j) dv) l)))))
                             (aset o l acc))))
                       (let [logits (double-array V)]
                         (dotimes [c V]
                           (let [off (* (long c) dv)]
                             (loop [l 0 acc (aget bo c)]
                               (if (< l dv)
                                 (recur (inc l) (+ acc (* (aget Wo (+ off l)) (aget o l))))
                                 (aset logits c acc)))))
                         (let [probs (softmax logits)
                               target (if (< (inc t) T) (aget toks (inc t)) -1)
                               step-loss (if (>= target 0)
                                           (- (Math/log (Math/max 1e-300 (aget probs target))))
                                           0.0)]
                           (conj! cache {:token tok :target target :e e :q q :k kk :v v
                                         :z z :g g :S Snew :o o :logits logits :probs probs})
                           (System/arraycopy Snew 0 S 0 (alength Snew))
                           (recur (inc t) (+ loss step-loss))))
                       )))
                 loss))]
    {:cache (persistent! cache)
     :loss loss
     :n-pred (max 0 (dec T))
     :final-state S}))

(defn backward
  "Gradients of the mean cross-entropy loss w.r.t. every parameter, given the
  forward cache. Returns a map of the same keys as :params, each a flat
  double-array."
  [{:keys [vocab d-in d-k d-v params]} fwd]
  (let [V (long vocab) di (long d-in) dk (long d-k) dv (long d-v)
        cache (:cache fwd)
        T (count cache)
        inv-n (/ 1.0 (double (max 1 (long (:n-pred fwd)))))
        ^doubles E (:E params) ^doubles Wq (:Wq params) ^doubles Wk (:Wk params)
        ^doubles Wv (:Wv params) ^doubles Wg (:Wg params) ^doubles Wo (:Wo params)
        grads {:E (zeros (* V di))
               :Wq (zeros (* dk di)) :Wk (zeros (* dk di))
               :Wv (zeros (* dv di)) :Wg (zeros (* dk di))
               :bg (zeros dk)
               :Wo (zeros (* V dv))
               :bo (zeros V)}
        ^doubles dE (:E grads) ^doubles dWq (:Wq grads) ^doubles dWk (:Wk grads)
        ^doubles dWv (:Wv grads) ^doubles dWg (:Wg grads) ^doubles dbg (:bg grads)
        ^doubles dWo (:Wo grads) ^doubles dbo (:bo grads)
        zero-state (zeros (* dk dv))]
    (loop [t (dec T) ^doubles dS-carry zero-state]
      (if (>= t 0)
        (let [step (nth cache t)
              token (long (:token step))
              target (long (:target step))
              ^doubles e (:e step) ^doubles q (:q step) ^doubles kk (:k step)
              ^doubles v (:v step) ^doubles g (:g step) ^doubles S (:S step)
              ^doubles o (:o step) ^doubles probs (:probs step)
              ^doubles Sprev (if (pos? t) ^doubles (:S (nth cache (dec t))) zero-state)
              ;; dlogits (already scaled by 1/n-pred)
              ^doubles dlogits
              (let [a (double-array V)]
                (when (>= target 0)
                  (dotimes [c V] (aset a c (* inv-n (aget probs c))))
                  (aset a target (* inv-n (- (aget probs target) 1.0))))
                a)
              _ (dotimes [c V] (aset dbo c (+ (aget dbo c) (aget dlogits c))))
              ;; readout gradient
              ^doubles do (double-array dv)
              _ (dotimes [c V]
                  (let [dl (aget dlogits c)]
                    (when (not= dl 0.0)
                      (let [off (* (long c) dv)]
                        (dotimes [l dv]
                          (aset dWo (+ off l) (+ (aget dWo (+ off l)) (* dl (aget o l)))))))))
              _ (dotimes [l dv]
                  (loop [c 0 acc 0.0]
                    (if (< c V)
                      (recur (inc c) (+ acc (* (aget dlogits c) (aget Wo (+ (* (long c) dv) l)))))
                      (aset do l acc))))
              ;; dq from state read; dS from read + carry
              ^doubles dq (double-array dk)
              ^doubles dS (double-array (* dk dv))
              _ (dotimes [j dk]
                  (let [qj (aget q j) off (* (long j) dv)]
                    (loop [l 0 acc 0.0]
                      (if (< l dv)
                        (let [sl (aget S (+ off l))]
                          (aset dS (+ off l) (+ (aget dS-carry (+ off l)) (* qj (aget do l))))
                          (recur (inc l) (+ acc (* (aget do l) sl))))
                        (aset dq j acc)))))
              ;; recurrence gradients
              ^doubles dg (double-array dk)
              ^doubles dk-vec (double-array dk)
              ^doubles dv-vec (double-array dv)
              _ (dotimes [j dk]
                  (let [off (* (long j) dv)]
                    (loop [l 0 a-g 0.0 a-k 0.0]
                      (if (< l dv)
                        (let [ds (aget dS (+ off l))]
                          (aset dv-vec l (+ (aget dv-vec l) (* ds (aget kk j))))
                          (recur (inc l)
                                 (+ a-g (* ds (aget Sprev (+ off l))))
                                 (+ a-k (* ds (aget v l)))))
                        (do
                          (aset dg j a-g)
                          (aset dk-vec j a-k))))))
              ^doubles dS-prev (zeros (* dk dv))
              _ (dotimes [j dk]
                  (let [off (* (long j) dv) gj (aget g j)]
                    (dotimes [l dv]
                      (aset dS-prev (+ off l) (* gj (aget dS (+ off l)))))))
              ;; gate sigmoid backward; projections backward
              ^doubles dz (double-array dk)
              _ (dotimes [j dk]
                  (let [gj (aget g j)]
                    (aset dz j (* (aget dg j) gj (- 1.0 gj)))
                    (aset dbg j (+ (aget dbg j) (aget dz j)))))
              ;; dWq/dWk/dWv/dWg and de
              ^doubles de (double-array di)]
          (dotimes [j dk]
            (let [off (* (long j) di)
                  dqj (aget dq j) dkj (aget dk-vec j) dzj (aget dz j)]
              (dotimes [i di]
                (let [ei (aget e i)]
                  (aset dWq (+ off i) (+ (aget dWq (+ off i)) (* dqj ei)))
                  (aset dWk (+ off i) (+ (aget dWk (+ off i)) (* dkj ei)))
                  (aset dWg (+ off i) (+ (aget dWg (+ off i)) (* dzj ei)))
                  (aset de i (+ (aget de i)
                                (* (aget Wq (+ off i)) dqj)
                                (* (aget Wk (+ off i)) dkj)
                                (* (aget Wg (+ off i)) dzj)))))))
          (dotimes [l dv]
            (let [off (* (long l) di) dvl (aget dv-vec l)]
              (dotimes [i di]
                (let [ei (aget e i)]
                  (aset dWv (+ off i) (+ (aget dWv (+ off i)) (* dvl ei)))
                  (aset de i (+ (aget de i) (* (aget Wv (+ off i)) dvl)))))))
          (let [eoff (* token di)]
            (dotimes [i di]
              (aset dE (+ eoff i) (+ (aget dE (+ eoff i)) (aget de i)))))
          (recur (dec t) dS-prev))
        grads))))

(defn- adam-step!
  [{:keys [params opt] :as model} grads
   {:keys [lr beta1 beta2 eps weight-decay]
    :or {lr 0.05 beta1 0.9 beta2 0.999 eps 1e-8 weight-decay 0.0}}]
  (let [t (inc (long (:step model)))
        b1 (double beta1) b2 (double beta2)
        b1t (- 1.0 (Math/pow b1 t))
        b2t (- 1.0 (Math/pow b2 t))
        lr (double lr) wd (double weight-decay) eps (double eps)]
    (doseq [k (keys params)]
      (let [^doubles p (get params k)
            ^doubles gr (get grads k)
            ^doubles m (get-in opt [k :m])
            ^doubles v (get-in opt [k :v])
            n (alength p)]
        (dotimes [i n]
          (let [g (+ (aget gr i) (* wd (aget p i)))
                mi (+ (* b1 (aget m i)) (* (- 1.0 b1) g))
                vi (+ (* b2 (aget v i)) (* (- 1.0 b2) g g))]
            (aset m i mi)
            (aset v i vi)
            (let [mh (/ mi b1t)
                  vh (/ vi b2t)]
              (aset p i (- (aget p i) (* lr (/ mh (+ (Math/sqrt vh) eps))))))))))
    (assoc model :step t)))

(defn- argmax ^long [^doubles p]
  (let [n (alength p)]
    (loop [i 0 bi 0 bv (- (Double/MAX_VALUE))]
      (if (< i n)
        (if (> (aget p i) bv)
          (recur (inc i) i (aget p i))
          (recur (inc i) bi bv))
        bi))))

(defn- sequence-metrics [fwd]
  (let [preds (filter (fn [st] (>= (long (:target st)) 0)) (:cache fwd))
        n (count preds)
        correct (count (filter (fn [st] (= (argmax ^doubles (:probs st)) (long (:target st)))) preds))]
    {:n n
     :loss (if (pos? n) (/ (double (:loss fwd)) (double n)) 0.0)
     :correct correct
     :accuracy (if (pos? n) (/ (double correct) (double n)) 0.0)}))

(defn train-step!
  "One full-batch gradient step on `tokens` (a sequence): forward, backward,
  Adam. Returns {:model :loss :accuracy}. The parameter arrays are mutated in
  place; the returned model has the incremented step."
  ([model tokens] (train-step! model tokens {}))
  ([model tokens opts]
   (let [fwd (forward model tokens)
         grads (backward model fwd)
         model (adam-step! model grads opts)
         m (sequence-metrics fwd)]
     {:model model :loss (:loss m) :accuracy (:accuracy m)})))

(defn evaluate
  "Mean loss and next-token accuracy over a collection of token sequences."
  [model sequences]
  (let [res (mapv #(sequence-metrics (forward model %)) sequences)
        total-n (reduce + (map :n res))
        total-loss (reduce + (map (fn [r] (* (:loss r) (:n r))) res))
        total-correct (reduce + (map :correct res))]
    {:loss (if (pos? total-n) (/ (double total-loss) (double total-n)) 0.0)
     :accuracy (if (pos? total-n) (/ (double total-correct) (double total-n)) 0.0)}))

(defn next-probs
  "Next-token probability vector after a prefix of tokens (uniform for an
  empty prefix). Runs a forward pass over the prefix and reads the last
  position's softmax."
  ^doubles [{:keys [^long vocab] :as model} prefix]
  (let [V (long vocab)
        toks (vec prefix)]
    (if (empty? toks)
      (let [p (double-array V) u (/ 1.0 (double V))]
        (dotimes [i V] (aset p i u))
        p)
      (let [f (forward model toks)
            last-step (peek (:cache f))]
        (:probs last-step)))))

(defn spiking-readout
  "Run the output projection Wo of a GLA model on hidden vector `o` through
  adaptive-threshold spiking and event-driven spike accumulation instead of
  dense multiplication. Returns {:logits :vth :spikes :sparsity :dense-error
  :relative-error}; the dense reference is Wo*o + bo."
  [{:keys [^long vocab ^long d-v params]} ^doubles o]
  (let [V (long vocab) dv (long d-v)
        ^doubles Wo (:Wo params) ^doubles bo (:bo params)
        {:keys [counts vth]} (spk/adaptive-threshold o 3.0)
        enc (spk/bitwise-spikes counts {:bidirectional? true})
        accum (spk/spike-accumulate enc Wo V dv)
        logits (double-array V)
        dense (double-array V)]
    (dotimes [c V]
      (let [off (* (long c) dv)]
        (aset logits c (+ (aget bo c) (* (double vth) (aget accum c))))
        (aset dense c (+ (aget bo c) (loop [l 0 acc 0.0]
                                       (if (< l dv)
                                         (recur (inc l) (+ acc (* (aget Wo (+ off l)) (aget o l))))
                                         acc))))))
    (let [err (loop [i 0 s 0.0]
                (if (< i V)
                  (let [d (- (aget logits i) (aget dense i))]
                    (recur (inc i) (+ s (* d d))))
                  (Math/sqrt s)))
          norm (loop [i 0 s 0.0]
                 (if (< i V)
                   (let [d (aget dense i)]
                     (recur (inc i) (+ s (* d d))))
                   (Math/sqrt s)))]
      {:logits logits :vth vth :spikes enc :sparsity (spk/sparsity enc)
       :dense-error err :relative-error (/ err (Math/max 1e-12 norm))})))
