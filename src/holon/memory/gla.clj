(ns holon.memory.gla
  "A tiny trainable Gated Linear Attention (GLA) block, the gradient-trained
  side of the compressed-memory expert (SpikingBrain eqs. 10-11), with the
  ingredients that made the Mamba-lite baseline strong:

      emb_t   = E[token_t]                                   (d-in)
      e_t     = conv1d-depthwise-causal(emb_t, kernel 3)      (d-in)
      q_t, k_t, v_t, z_t = W_q e_t, W_k e_t, W_v e_t, W_g e_t + b_g
      g_t     = sigmoid(z_t)
      S_t[j,l] = g_t[j] * S_{t-1}[j,l] + k_t[j] * v_t[l]      (dk x dv state)
      o_t     = (q_t^T S_t) * silu(W_z e_t + b_z)              (dv)
      logits_t = W_o o_t + b_o

  Forward and backward through the causal convolution, gate, recurrence and
  readout are hand-written loops (no autograd) and gradient-checked against
  finite differences. Parameters are flat double-arrays updated in place;
  Adam state lives alongside them. Sequence length is unlimited (BPTT over
  the sequence given); the state is constant-size, independent of length.
  This is the gradient glue of the proposal, not the main learner."
  (:require [holon.rng :as rng]
            [holon.spiking :as spk]))

(set! *unchecked-math* true)

(defn- zeros ^doubles [^long n] (double-array n))

(defn- fill-uniform! ^doubles [^doubles a ^double scale ^longs r]
  (dotimes [i (alength a)]
    (aset a i (* scale (- (* 2.0 (rng/next-double! r)) 1.0))))
  a)

(defn init-model
  "Create a GLA model. Options: :vocab :d-in :d-k :d-v :seed :conv-kernel
  (causal depthwise conv width, default 3; 1 disables the conv)."
  [{:keys [vocab d-in d-k d-v seed conv-kernel]
    :or {vocab 8 d-in 8 d-k 6 d-v 4 seed 42 conv-kernel 3}}]
  (let [V (long vocab) di (long d-in) dk (long d-k) dv (long d-v) K (long conv-kernel)]
    (when-not (and (pos? V) (pos? di) (pos? dk) (pos? dv))
      (throw (ex-info "GLA dimensions must be positive"
                      {:vocab V :d-in di :d-k dk :d-v dv})))
    (when (< K 1)
      (throw (ex-info "conv-kernel must be at least 1" {:conv-kernel K})))
    (let [r (rng/make-rng seed)
          sc-in (/ 1.0 (Math/sqrt (double di)))
          sc-o (/ 1.0 (Math/sqrt (double dv)))
          conv-k (double-array (* di K))]
      ;; start near an exponential-decay FIR (strong at lag 0, weaker later)
      (dotimes [i di]
        (dotimes [l K]
          (aset conv-k (+ (* (long i) K) l)
                (* (Math/pow 0.5 (double l)) (if (= l 0) 0.7 0.3)))))
      ;; Draw parameters in an explicit fixed order; drawing inside a map
      ;; literal would depend on evaluation order.
      (let [E (fill-uniform! (zeros (* V di)) 0.3 r)
            Wq (fill-uniform! (zeros (* dk di)) sc-in r)
            Wk (fill-uniform! (zeros (* dk di)) sc-in r)
            Wv (fill-uniform! (zeros (* dv di)) sc-in r)
            Wg (fill-uniform! (zeros (* dk di)) sc-in r)
            Wz (fill-uniform! (zeros (* dv di)) sc-in r)
            Wr (fill-uniform! (zeros (* dv di)) sc-in r)
            Wo (fill-uniform! (zeros (* V dv)) sc-o r)
            rms-g (let [g (double-array dv)] (dotimes [i dv] (aset g i 1.0)) g)
            params {:E E
                    :conv-k conv-k
                    :conv-b (zeros di)
                    :Wq Wq
                    :Wk Wk
                    :Wv Wv
                    :Wg Wg
                    :bg (zeros dk)
                    :Wz Wz
                    :bz (zeros dv)
                    :Wr Wr
                    :br (zeros dv)
                    :rms-g rms-g
                    :Wo Wo
                    :bo (zeros V)}]
        {:vocab V :d-in di :d-k dk :d-v dv :conv-kernel K :params params
         :opt (into {} (for [k (keys params)]
                         [k {:m (zeros (alength ^doubles (get params k)))
                             :v (zeros (alength ^doubles (get params k)))}]))
         :step 0}))))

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

(defn param-count
  "Total number of scalar parameters in a GLA model, matching the flat
  arrays in :params."
  ^long [{:keys [params]}]
  (reduce (fn [^long acc k]
            (+ acc (alength ^doubles (get params k))))
          0 (keys params)))

(defn forward
  "Forward pass over a token sequence. Returns {:cache :loss :n-pred
  :final-state} where :loss is the sum of next-token cross-entropies
  (t -> t+1) over the sequence."
  [{:keys [vocab d-in d-k d-v conv-kernel params]} tokens]
  (let [V (long vocab) di (long d-in) dk (long d-k) dv (long d-v) K (long conv-kernel)
        toks (if (instance? (Class/forName "[J") tokens) tokens (long-array (map long tokens)))
        T (alength toks)
        ^doubles E (:E params) ^doubles conv-k (:conv-k params) ^doubles conv-b (:conv-b params)
        ^doubles Wq (:Wq params) ^doubles Wk (:Wk params) ^doubles Wv (:Wv params)
        ^doubles Wg (:Wg params) ^doubles bg (:bg params)
        ^doubles Wz (:Wz params) ^doubles bz (:bz params) ^doubles Wr (:Wr params) ^doubles br (:br params)
        ^doubles rms-g (:rms-g params) ^doubles Wo (:Wo params) ^doubles bo (:bo params)
        S (zeros (* dk dv))
        cache (transient [])
        loss (loop [t 0 loss 0.0]
               (if (< t T)
                 (let [tok (aget toks t)
                       emb (double-array di)
                       _ (System/arraycopy E (* tok di) emb 0 di)
                       e (double-array di)]
                   ;; causal depthwise conv over raw embeddings at lags 0..K-1
                   (dotimes [i di]
                     (let [base (* (long i) K)]
                       (loop [l 0 acc (aget conv-b i)]
                         (if (< l K)
                           (let [t2 (- (long t) (long l))
                                 acc (if (>= t2 0)
                                       (let [pt (aget toks t2)
                                             pv (aget E (+ (* pt di) (long i)))]
                                         (+ acc (* (aget conv-k (+ base l)) pv)))
                                       acc)]
                             (recur (inc l) acc))
                           (aset e i acc)))))
                   (let [q (double-array dk) kk (double-array dk) v (double-array dv)
                         z (double-array dk) g (double-array dk)
                         zg (double-array dv) sil (double-array dv) rgate (double-array dv)]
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
                         (loop [i 0 av 0.0 az 0.0 ar 0.0]
                           (if (< i di)
                             (let [ei (aget e i)]
                               (recur (inc i)
                                      (+ av (* (aget Wv (+ off i)) ei))
                                      (+ az (* (aget Wz (+ off i)) ei))
                                      (+ ar (* (aget Wr (+ off i)) ei))))
                             (do
                               (aset v l av)
                               (let [zl (+ az (aget bz l))
                                     sg (sigmoid zl)]
                                 (aset zg l zl)
                                 (aset sil l (* zl sg)))
                               (aset rgate l (sigmoid (+ ar (aget br l)))))))))
                     (let [Snew (zeros (* dk dv))]
                       (dotimes [j dk]
                         (let [gj (aget g j) kj (aget kk j) off (* (long j) dv)]
                           (dotimes [l dv]
                             (aset Snew (+ off l)
                                   (+ (* gj (aget rgate l) (aget S (+ off l)))
                                      (* kj (aget v l)))))))
                       (let [o-pre (double-array dv)
                             o (double-array dv)]
                         (dotimes [l dv]
                           (let [val (loop [j 0 acc 0.0]
                                       (if (< j dk)
                                         (recur (inc j) (+ acc (* (aget q j) (aget Snew (+ (* (long j) dv) l)))))
                                         acc))]
                             (aset o-pre l val)
                             (aset o l (* val (aget sil l)))))
                         (let [sq (loop [l 0 s 0.0]
                                    (if (< l dv)
                                      (let [v (aget o l)] (recur (inc l) (+ s (* v v))))
                                      s))
                               rms (Math/sqrt (+ 1e-5 (/ sq (double dv))))
                               o-norm (double-array dv)]
                           (dotimes [l dv] (aset o-norm l (* (aget rms-g l) (/ (aget o l) rms))))
                           (let [logits (double-array V)]
                             (dotimes [c V]
                               (let [off (* (long c) dv)]
                                 (loop [l 0 acc (aget bo c)]
                                   (if (< l dv)
                                     (recur (inc l) (+ acc (* (aget Wo (+ off l)) (aget o-norm l))))
                                     (aset logits c acc)))))
                             (let [probs (softmax logits)
                                   target (if (< (inc t) T) (aget toks (inc t)) -1)
                                   step-loss (if (>= target 0)
                                               (- (Math/log (Math/max 1e-300 (aget probs target))))
                                               0.0)]
                               (conj! cache {:token tok :target target :emb emb :e e
                                             :q q :k kk :v v :z z :g g :zg zg :sil sil
                                             :S Snew :rgate rgate :o-pre o-pre :o-gated o :rms rms
                                             :o o-norm :logits logits :probs probs})
                               (System/arraycopy Snew 0 S 0 (alength Snew))
                               (recur (inc t) (+ loss step-loss)))))))
                     ))
                 loss))]
    {:cache (persistent! cache)
     :loss loss
     :n-pred (max 0 (dec T))
     :final-state S}))

(defn init-stream-state
  "Fresh inference state for streaming next-token probabilities (no prefix).
  Carries the recurrent state, recent token ids for the causal conv, and the
  last token's softmax; each new token is processed once in O(1) memory."
  [{:keys [^long vocab ^long d-k ^long d-v]}]
  (let [V (long vocab)
        p (double-array V)
        u (/ 1.0 (double V))]
    (dotimes [i V] (aset p i u))
    {:S (zeros (* d-k d-v))
     :recent []
     :probs p}))

(defn stream-advance
  "Process one token `tok` on streaming inference state `state`, returning
  the next state whose :probs are the next-token distribution after `tok`.
  Equivalent to `next-probs` over the accumulated prefix but without
  recomputing the prefix."
  [{:keys [^long vocab ^long d-in ^long d-k ^long d-v ^long conv-kernel params]} state ^long tok]
  (let [V (long vocab) di (long d-in) dk (long d-k) dv (long d-v) K (long conv-kernel)
        ^doubles E (:E params) ^doubles conv-k (:conv-k params) ^doubles conv-b (:conv-b params)
        ^doubles Wq (:Wq params) ^doubles Wk (:Wk params) ^doubles Wv (:Wv params)
        ^doubles Wg (:Wg params) ^doubles bg (:bg params)
        ^doubles Wz (:Wz params) ^doubles bz (:bz params) ^doubles Wr (:Wr params) ^doubles br (:br params)
        ^doubles rms-g (:rms-g params) ^doubles Wo (:Wo params) ^doubles bo (:bo params)
        ^doubles S (:S state)
        recent (:recent state)
        nrec (count recent)
        e (double-array di)]
    (dotimes [i di]
      (let [base (* (long i) K)]
        (loop [l 0 acc (aget conv-b i)]
          (if (< l K)
            (let [acc (cond
                        (zero? l) (+ acc (* (aget conv-k (+ base l)) (aget E (+ (* tok di) (long i)))))
                        (<= l nrec) (let [pt (long (nth recent (- nrec l)))]
                                      (+ acc (* (aget conv-k (+ base l)) (aget E (+ (* pt di) (long i))))))
                        :else acc)]
              (recur (inc l) acc))
            (aset e i acc)))))
    (let [q (double-array dk) kk (double-array dk) v (double-array dv)
          g (double-array dk) zg (double-array dv) sil (double-array dv) rgate (double-array dv)]
      (dotimes [j dk]
        (let [off (* (long j) di)]
          (loop [i 0 aq 0.0 ak 0.0 aw 0.0]
            (if (< i di)
              (let [ei (aget e i)]
                (recur (inc i)
                       (+ aq (* (aget Wq (+ off i)) ei))
                       (+ ak (* (aget Wk (+ off i)) ei))
                       (+ aw (* (aget Wg (+ off i)) ei))))
              (do (aset q j aq)
                  (aset kk j ak)
                  (aset g j (sigmoid (+ aw (aget bg j)))))))))
      (dotimes [l dv]
        (let [off (* (long l) di)]
          (loop [i 0 av 0.0 az 0.0 ar 0.0]
            (if (< i di)
              (let [ei (aget e i)]
                (recur (inc i)
                       (+ av (* (aget Wv (+ off i)) ei))
                       (+ az (* (aget Wz (+ off i)) ei))
                       (+ ar (* (aget Wr (+ off i)) ei))))
              (do (aset v l av)
                  (let [zl (+ az (aget bz l))
                        sg (sigmoid zl)]
                    (aset zg l zl)
                    (aset sil l (* zl sg)))
                  (aset rgate l (sigmoid (+ ar (aget br l)))))))))
      (let [Snew (zeros (* dk dv))]
        (dotimes [j dk]
          (let [gj (aget g j) kj (aget kk j) off (* (long j) dv)]
            (dotimes [l dv]
              (aset Snew (+ off l)
                    (+ (* gj (aget rgate l) (aget S (+ off l)))
                       (* kj (aget v l)))))))
        (let [o (double-array dv)]
          (dotimes [l dv]
            (let [val (loop [j 0 acc 0.0]
                        (if (< j dk)
                          (recur (inc j) (+ acc (* (aget q j) (aget Snew (+ (* (long j) dv) l)))))
                          acc))]
              (aset o l (* val (aget sil l)))))
          (let [sq (loop [l 0 s 0.0]
                     (if (< l dv)
                       (let [vv (aget o l)] (recur (inc l) (+ s (* vv vv))))
                       s))
                rms (Math/sqrt (+ 1e-5 (/ sq (double dv))))
                o-norm (double-array dv)]
            (dotimes [l dv] (aset o-norm l (* (aget rms-g l) (/ (aget o l) rms))))
            (let [logits (double-array V)]
              (dotimes [c V]
                (let [off (* (long c) dv)]
                  (loop [l 0 acc (aget bo c)]
                    (if (< l dv)
                      (recur (inc l) (+ acc (* (aget Wo (+ off l)) (aget o-norm l))))
                      (aset logits c acc)))))
              (let [probs (softmax logits)
                    recent' (if (> K 1)
                              (vec (take-last (dec K) (conj recent tok)))
                              [])]
                {:S Snew :recent recent' :probs probs}))))))))

(defn backward
  "Gradients of the mean cross-entropy loss w.r.t. every parameter."
  [{:keys [vocab d-in d-k d-v conv-kernel params]} fwd]
  (let [V (long vocab) di (long d-in) dk (long d-k) dv (long d-v) K (long conv-kernel)
        cache (:cache fwd)
        T (count cache)
        inv-n (/ 1.0 (double (max 1 (long (:n-pred fwd)))))
        ^doubles E (:E params) ^doubles conv-k (:conv-k params)
        ^doubles Wq (:Wq params) ^doubles Wk (:Wk params) ^doubles Wv (:Wv params)
        ^doubles Wg (:Wg params) ^doubles Wz (:Wz params) ^doubles Wr (:Wr params)
        ^doubles rms-g (:rms-g params) ^doubles Wo (:Wo params)
        grads {:E (zeros (* V di))
               :conv-k (zeros (* di K)) :conv-b (zeros di)
               :Wq (zeros (* dk di)) :Wk (zeros (* dk di))
               :Wv (zeros (* dv di)) :Wg (zeros (* dk di))
               :bg (zeros dk)
               :Wz (zeros (* dv di)) :bz (zeros dv)
               :Wr (zeros (* dv di)) :br (zeros dv)
               :rms-g (zeros dv)
               :Wo (zeros (* V dv)) :bo (zeros V)}
        ^doubles dE (:E grads) ^doubles dConvK (:conv-k grads) ^doubles dConvB (:conv-b grads)
        ^doubles dWq (:Wq grads) ^doubles dWk (:Wk grads) ^doubles dWv (:Wv grads)
        ^doubles dWg (:Wg grads) ^doubles dbg (:bg grads)
        ^doubles dWz (:Wz grads) ^doubles dbz (:bz grads)
        ^doubles dWr (:Wr grads) ^doubles dbr (:br grads) ^doubles drms (:rms-g grads)
        ^doubles dWo (:Wo grads) ^doubles dbo (:bo grads)
        zero-state (zeros (* dk dv))]
    (loop [t (dec T) ^doubles dS-carry zero-state]
      (if (>= t 0)
        (let [step (nth cache t)
              token (long (:token step))
              target (long (:target step))
              ^doubles e (:e step) ^doubles q (:q step) ^doubles kk (:k step)
              ^doubles v (:v step) ^doubles g (:g step) ^doubles S (:S step)
              ^doubles o-pre (:o-pre step) ^doubles o (:o step) ^doubles probs (:probs step)
              ^doubles o-gated (:o-gated step) ^doubles rms (:rms step)
              ^doubles zg (:zg step) ^doubles sil (:sil step) ^doubles rgate (:rgate step)
              ^doubles Sprev (if (pos? t) ^doubles (:S (nth cache (dec t))) zero-state)
              ^doubles dlogits
              (let [a (double-array V)]
                (when (>= target 0)
                  (dotimes [c V] (aset a c (* inv-n (aget probs c))))
                  (aset a target (* inv-n (- (aget probs target) 1.0))))
                a)
              _ (dotimes [c V] (aset dbo c (+ (aget dbo c) (aget dlogits c))))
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
              ;; RMSNorm backward (from readout gradient do to gated output)
              _ (let [inv-r (/ 1.0 (double rms))
                      dot (loop [j 0 s 0.0]
                            (if (< j dv)
                              (recur (inc j) (+ s (* (aget do j) (aget rms-g j) (aget o-gated j))))
                              s))]
                  (dotimes [l dv]
                    (let [og (aget o-gated l)]
                      (aset drms l (+ (aget drms l) (* (aget do l) og inv-r)))
                      ;; reuse do array in place for gradient wrt gated output
                      (aset do l (- (* (aget rms-g l) inv-r (aget do l))
                                    (/ (* og dot) (* (double dv) (double rms) (double rms) (double rms))))))))
              ;; silu output gate backward
              ^doubles do-pre (double-array dv)
              ^doubles dgate-z (double-array dv)
              _ (dotimes [l dv]
                  (let [zl (aget zg l) sg (sigmoid zl)]
                    (aset do-pre l (* (aget do l) (aget sil l)))
                    (aset dgate-z l (* (aget do l) (aget o-pre l) sg (+ 1.0 (* zl (- 1.0 sg))))))
                  (aset dbz l (+ (aget dbz l) (aget dgate-z l))))
              ^doubles dq (double-array dk)
              ^doubles dS (double-array (* dk dv))
              _ (dotimes [j dk]
                  (let [qj (aget q j) off (* (long j) dv)]
                    (loop [l 0 acc 0.0]
                      (if (< l dv)
                        (let [sl (aget S (+ off l))]
                          (aset dS (+ off l) (+ (aget dS-carry (+ off l)) (* qj (aget do-pre l))))
                          (recur (inc l) (+ acc (* (aget do-pre l) sl))))
                        (aset dq j acc)))))
              ^doubles dg (double-array dk)
              ^doubles dk-vec (double-array dk)
              ^doubles dv-vec (double-array dv)
              ^doubles dr (double-array dv)
              _ (dotimes [j dk]
                  (let [off (* (long j) dv) gj (aget g j)]
                    (loop [l 0 a-g 0.0 a-k 0.0]
                      (if (< l dv)
                        (let [ds (aget dS (+ off l))
                              rl (aget rgate l)
                              sp (aget Sprev (+ off l))]
                          (aset dv-vec l (+ (aget dv-vec l) (* ds (aget kk j))))
                          (aset dr l (+ (aget dr l) (* ds gj sp)))
                          (recur (inc l)
                                 (+ a-g (* ds rl sp))
                                 (+ a-k (* ds (aget v l)))))
                        (do
                          (aset dg j a-g)
                          (aset dk-vec j a-k))))))
              ^doubles dS-prev (zeros (* dk dv))
              _ (dotimes [j dk]
                  (let [off (* (long j) dv) gj (aget g j)]
                    (dotimes [l dv]
                      (aset dS-prev (+ off l) (* gj (aget rgate l) (aget dS (+ off l)))))))
              ^doubles dz (double-array dk)
              _ (dotimes [j dk]
                  (let [gj (aget g j)]
                    (aset dz j (* (aget dg j) gj (- 1.0 gj)))
                    (aset dbg j (+ (aget dbg j) (aget dz j)))))
              ^doubles dzr (double-array dv)
              _ (dotimes [l dv]
                  (let [rl (aget rgate l)]
                    (aset dzr l (* (aget dr l) rl (- 1.0 rl)))
                    (aset dbr l (+ (aget dbr l) (aget dzr l)))))
              ^doubles d-e (double-array di)]
          (dotimes [j dk]
            (let [off (* (long j) di)
                  dqj (aget dq j) dkj (aget dk-vec j) dzj (aget dz j)]
              (dotimes [i di]
                (let [ei (aget e i)]
                  (aset dWq (+ off i) (+ (aget dWq (+ off i)) (* dqj ei)))
                  (aset dWk (+ off i) (+ (aget dWk (+ off i)) (* dkj ei)))
                  (aset dWg (+ off i) (+ (aget dWg (+ off i)) (* dzj ei)))
                  (aset d-e i (+ (aget d-e i)
                                 (* (aget Wq (+ off i)) dqj)
                                 (* (aget Wk (+ off i)) dkj)
                                 (* (aget Wg (+ off i)) dzj)))))))
          (dotimes [l dv]
            (let [off (* (long l) di) dvl (aget dv-vec l) dzl (aget dgate-z l) dzrl (aget dzr l)]
              (dotimes [i di]
                (let [ei (aget e i)]
                  (aset dWv (+ off i) (+ (aget dWv (+ off i)) (* dvl ei)))
                  (aset dWz (+ off i) (+ (aget dWz (+ off i)) (* dzl ei)))
                  (aset dWr (+ off i) (+ (aget dWr (+ off i)) (* dzrl ei)))
                  (aset d-e i (+ (aget d-e i)
                                 (* (aget Wv (+ off i)) dvl)
                                 (* (aget Wz (+ off i)) dzl)
                                 (* (aget Wr (+ off i)) dzrl)))))))
          ;; conv backward: to conv params and to raw embeddings at t, t-1, ...
          (let [^doubles emb (double-array di)]
            (System/arraycopy ^doubles (:emb step) 0 emb 0 di)
            (dotimes [i di]
              (aset dConvB i (+ (aget dConvB i) (aget d-e i)))
              (dotimes [l K]
                (let [t2 (- (long t) (long l))]
                  (when (>= t2 0)
                    (let [past (nth cache t2)
                          past-token (long (:token past))
                          ^doubles past-emb (:emb past)
                          pv (aget past-emb i)]
                      (aset dConvK (+ (* (long i) K) l)
                            (+ (aget dConvK (+ (* (long i) K) l))
                               (* (aget d-e i) pv)))
                      (aset dE (+ (* past-token di) i)
                            (+ (aget dE (+ (* past-token di) i))
                               (* (aget d-e i) (aget conv-k (+ (* (long i) K) l)))))))))))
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
        lr (double lr) wd (double weight-decay) eps (double eps)
        decay-keys #{:E :conv-k :Wq :Wk :Wv :Wg :Wz :Wr :Wo}]
    (doseq [k (keys params)]
      (let [^doubles p (get params k)
            ^doubles gr (get grads k)
            ^doubles m (get-in opt [k :m])
            ^doubles v (get-in opt [k :v])
            n (alength p)
            decay? (contains? decay-keys k)]
        (dotimes [i n]
          (let [g (aget gr i)
                mi (+ (* b1 (aget m i)) (* (- 1.0 b1) g))
                vi (+ (* b2 (aget v i)) (* (- 1.0 b2) g g))]
            (aset m i mi)
            (aset v i vi)
            (let [mh (/ mi b1t)
                  vh (/ vi b2t)
                  p1 (- (aget p i) (* lr (/ mh (+ (Math/sqrt vh) eps))))
                  p2 (if (and decay? (pos? wd))
                       (* p1 (- 1.0 (* lr wd)))
                       p1)]
              (aset p i p2))))))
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
  Adam. Returns {:model :loss :accuracy}."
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

(defn score-stream
  "Evaluate next-token loss and accuracy over one whole token sequence in a
  single forward pass, carrying the recurrent state across every token with
  no chunk resets. Returns {:n :loss :accuracy :bpb}."
  [{:keys [vocab] :as model} tokens]
  (let [m (sequence-metrics (forward model tokens))]
    (assoc m :bpb (/ (:loss m) (Math/log 2.0)))))
