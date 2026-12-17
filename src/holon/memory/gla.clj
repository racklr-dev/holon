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
      up_t, gate_t = W_up o_t + b_up, W_gate o_t + b_gate      (d-ff, optional)
      o'_t    = o_t + W_down (silu(gate_t) * up_t) + b_down    (dv, d-ff > 0)
      rms_t   = RMSNorm(o'_t; rms_g)                           (dv)
      logits_t = W_o rms_t + b_o

  Forward and backward through the causal convolution, gate, recurrence and
  readout are hand-written loops (no autograd) and gradient-checked against
  finite differences. Parameters are flat double-arrays updated in place;
  Adam state lives alongside them. Sequence length is unlimited (BPTT over
  the sequence given); the state is constant-size, independent of length.
  This is the gradient glue of the proposal, not the main learner."
  (:require [holon.rng :as rng]
            [holon.spiking :as spk]
            [jolt.native :refer [native defnative]]))

(set! *unchecked-math* true)

(defn- zeros ^doubles [^long n] (double-array n))

(defn- fill-uniform! ^doubles [^doubles a ^double scale ^longs r]
  (dotimes [i (alength a)]
    (aset a i (* scale (- (* 2.0 (rng/next-double! r)) 1.0))))
  a)

(defn init-model
  "Create a GLA model. Options: :vocab :d-in :d-k :d-v :seed :conv-kernel
  (causal depthwise conv width, default 3; 1 disables the conv), :d-ff
  (SwiGLU FFN hidden width, default 0 disables the FFN)."
  [{:keys [vocab d-in d-k d-v seed conv-kernel d-ff]
    :or {vocab 8 d-in 8 d-k 6 d-v 4 seed 42 conv-kernel 3 d-ff 0}}]
  (let [V (long vocab) di (long d-in) dk (long d-k) dv (long d-v) K (long conv-kernel)
        dff (long d-ff)]
    (when-not (and (pos? V) (pos? di) (pos? dk) (pos? dv))
      (throw (ex-info "GLA dimensions must be positive"
                      {:vocab V :d-in di :d-k dk :d-v dv})))
    (when (< K 1)
      (throw (ex-info "conv-kernel must be at least 1" {:conv-kernel K})))
    (when (< dff 0)
      (throw (ex-info "d-ff must be non-negative" {:d-ff dff})))
    (let [r (rng/make-rng seed)
          sc-in (/ 1.0 (Math/sqrt (double di)))
          sc-o (/ 1.0 (Math/sqrt (double dv)))
          sc-ffn (/ 1.0 (Math/sqrt (double dv)))
          sc-ffn-down (if (pos? dff) (/ 1.0 (Math/sqrt (double dff))) 1.0)
          conv-k (double-array (* di K))]
      ;; start near an exponential-decay FIR (strong at lag 0, weaker later)
      (dotimes [i di]
        (dotimes [l K]
          (aset conv-k (+ (* (long i) K) l)
                (* (Math/pow 0.5 (double l)) (if (= l 0) 0.7 0.3)))))
      ;; Draw parameters in an explicit fixed order; drawing inside a map
      ;; literal would depend on evaluation order. FFN draws come after the
      ;; base block so d-ff 0 and d-ff > 0 share the same base initialization.
      (let [E (fill-uniform! (zeros (* V di)) 0.3 r)
            Wq (fill-uniform! (zeros (* dk di)) sc-in r)
            Wk (fill-uniform! (zeros (* dk di)) sc-in r)
            Wv (fill-uniform! (zeros (* dv di)) sc-in r)
            Wg (fill-uniform! (zeros (* dk di)) sc-in r)
            Wz (fill-uniform! (zeros (* dv di)) sc-in r)
            Wr (fill-uniform! (zeros (* dv di)) sc-in r)
            Wo (fill-uniform! (zeros (* V dv)) sc-o r)
            Wup (when (pos? dff) (fill-uniform! (zeros (* dff dv)) sc-ffn r))
            Wgate (when (pos? dff) (fill-uniform! (zeros (* dff dv)) sc-ffn r))
            Wdown (when (pos? dff) (fill-uniform! (zeros (* dv dff)) sc-ffn-down r))
            rms-g (let [g (double-array dv)] (dotimes [i dv] (aset g i 1.0)) g)
            base-params {:E E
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
                         :bo (zeros V)}
            params (if (pos? dff)
                     (assoc base-params
                            :Wup Wup :bup (zeros dff)
                            :Wgate Wgate :bgate (zeros dff)
                            :Wdown Wdown :bdown (zeros dv))
                     base-params)]
        {:vocab V :d-in di :d-k dk :d-v dv :conv-kernel K :d-ff dff :params params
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

(defnative native-sigmoid [x]
  (if (not= x x)
    x
    (if (>= x 0.0)
      (/ 1.0 (+ 1.0 (Math/exp (- x))))
      (let [e (Math/exp x)]
        (/ e (+ 1.0 e))))))

(def ^:private base-param-keys
  [:E :conv-k :conv-b :Wq :Wk :Wv :Wg :bg :Wz :bz :Wr :br :rms-g :Wo :bo])

(def ^:private ffn-param-keys
  [:Wup :bup :Wgate :bgate :Wdown :bdown])

(defn- param-keys-for [^long dff]
  (if (pos? dff) (into base-param-keys ffn-param-keys) base-param-keys))

(def ^:private buf-keys
  [:emb :e :q :k :v :z :g :zg :sil :S :rgate :o-pre :o-gated :o :rms :logits :probs])

(defn- param-size ^long [k ^long V ^long di ^long dk ^long dv ^long K ^long dff]
  (case k
    :E (* V di)
    :conv-k (* di K)
    :conv-b di
    :Wq (* dk di)
    :Wk (* dk di)
    :Wv (* dv di)
    :Wg (* dk di)
    :bg dk
    :Wz (* dv di)
    :bz dv
    :Wr (* dv di)
    :br dv
    :rms-g dv
    :Wo (* V dv)
    :bo V
    :Wup (* dff dv)
    :bup dff
    :Wgate (* dff dv)
    :bgate dff
    :Wdown (* dv dff)
    :bdown dv))

(defn- param-layout [V di dk dv K dff]
  (loop [ks (param-keys-for dff) offs {} off 0]
    (if (seq ks)
      (let [k (first ks)
            sz (param-size k V di dk dv K dff)]
        (recur (next ks) (assoc offs k off) (+ off sz)))
      [offs off])))

(defn- buf-size ^long [k ^long V ^long di ^long dk ^long dv ^long T]
  (case k
    :emb (* T di)
    :e (* T di)
    :q (* T dk)
    :k (* T dk)
    :v (* T dv)
    :z (* T dk)
    :g (* T dk)
    :zg (* T dv)
    :sil (* T dv)
    :S (* T dk dv)
    :rgate (* T dv)
    :o-pre (* T dv)
    :o-gated (* T dv)
    :o (* T dv)
    :rms T
    :logits (* T V)
    :probs (* T V)))

(defn- buf-layout [V di dk dv T]
  (loop [ks buf-keys offs {} off 0]
    (if (seq ks)
      (let [k (first ks)
            sz (buf-size k V di dk dv T)]
        (recur (next ks) (assoc offs k off) (+ off sz)))
      [offs off])))

(defn- pack-params ^doubles [offsets total params]
  (let [a (double-array total)]
    (doseq [k (keys offsets)]
      (let [^doubles src (get params k)]
        (System/arraycopy src 0 a (long (get offsets k)) (alength src))))
    a))

(defn- forward-region
  "Flat-buffer GLA forward over tokens. Reads packed parameters P and writes
  activations (including logits) into B."
  [^long V ^long di ^long dk ^long dv ^long K ^long dff ^long T
   ^longs toks ^longs tgts ^doubles P ^doubles B]
  (native ^{:specialize [V di dk dv K T] :max-variants 16}
           [^long V ^long di ^long dk ^long dv ^long K ^long dff ^long T
            ^longs toks ^longs tgts ^doubles P ^doubles B]
    (let [dkdv (* dk dv)
          oE 0
          oConvK (* V di)
          oConvB (+ oConvK (* di K))
          oWq (+ oConvB di)
          oWk (+ oWq (* dk di))
          oWv (+ oWk (* dk di))
          oWg (+ oWv (* dv di))
          oBg (+ oWg (* dk di))
          oWz (+ oBg dk)
          oBz (+ oWz (* dv di))
          oWr (+ oBz dv)
          oBr (+ oWr (* dv di))
          oRms (+ oBr dv)
          oWo (+ oRms dv)
          oBo (+ oWo (* V dv))
          oWup (+ oBo V)
          oBup (+ oWup (* dff dv))
          oWgate (+ oBup dff)
          oBgate (+ oWgate (* dff dv))
          oWdown (+ oBgate dff)
          oBdown (+ oWdown (* dv dff))
          bEmb 0
          bE (+ bEmb (* T di))
          bQ (+ bE (* T di))
          bK (+ bQ (* T dk))
          bV (+ bK (* T dk))
          bZ (+ bV (* T dv))
          bG (+ bZ (* T dk))
          bZg (+ bG (* T dk))
          bSil (+ bZg (* T dv))
          bS (+ bSil (* T dv))
          bRgate (+ bS (* T dkdv))
          bOPre (+ bRgate (* T dv))
          bOGated (+ bOPre (* T dv))
          bONorm (+ bOGated (* T dv))
          bRms (+ bONorm (* T dv))
          bLogits (+ bRms T)
          bProbs (+ bLogits (* T V))
          ffn-up (double-array (if (> dff 0) dff 1))
          ffn-gate (double-array (if (> dff 0) dff 1))
          ffn-h (double-array (if (> dff 0) dff 1))
          ffn-o (double-array dv)]
      (loop [t 0]
        (if (< t T)
          (let [tok (aget toks t)
                toff (* tok di)
                eoff (* t di)
                dkoff (* t dk)
                dvoff (* t dv)
                dkdvoff (* t dkdv)
                voff (* t V)]
            (dotimes [i di]
              (aset B (+ bEmb eoff i) (aget P (+ oE toff i))))
            (dotimes [i di]
              (let [base (* i K)]
                (loop [l 0 acc (aget P (+ oConvB i))]
                  (if (< l K)
                    (let [t2 (- t l)]
                      (if (>= t2 0)
                        (let [pt (aget toks t2)
                              pv (aget P (+ oE (* pt di) i))]
                          (recur (inc l)
                                 (+ acc (* (aget P (+ oConvK base l)) pv))))
                        (recur (inc l) acc)))
                    (aset B (+ bE eoff i) acc)))))
            (dotimes [j dk]
              (let [off (* j di)]
                (loop [i 0 aq 0.0 ak 0.0 aw 0.0]
                  (if (< i di)
                    (let [ei (aget B (+ bE eoff i))]
                      (recur (inc i)
                             (+ aq (* (aget P (+ oWq off i)) ei))
                             (+ ak (* (aget P (+ oWk off i)) ei))
                             (+ aw (* (aget P (+ oWg off i)) ei))))
                    (let [zval (+ aw (aget P (+ oBg j)))]
                      (aset B (+ bQ dkoff j) aq)
                      (aset B (+ bK dkoff j) ak)
                      (aset B (+ bZ dkoff j) zval)
                      (aset B (+ bG dkoff j) (native-sigmoid zval)))))))
            (dotimes [l dv]
              (let [off (* l di)]
                (loop [i 0 av 0.0 az 0.0 ar 0.0]
                  (if (< i di)
                    (let [ei (aget B (+ bE eoff i))]
                      (recur (inc i)
                             (+ av (* (aget P (+ oWv off i)) ei))
                             (+ az (* (aget P (+ oWz off i)) ei))
                             (+ ar (* (aget P (+ oWr off i)) ei))))
                    (let [zl (+ az (aget P (+ oBz l)))
                          sg (native-sigmoid zl)]
                      (aset B (+ bV dvoff l) av)
                      (aset B (+ bZg dvoff l) zl)
                      (aset B (+ bSil dvoff l) (* zl sg))
                      (aset B (+ bRgate dvoff l)
                            (native-sigmoid (+ ar (aget P (+ oBr l))))))))))
            (dotimes [j dk]
              (let [gj (aget B (+ bG dkoff j))
                    kj (aget B (+ bK dkoff j))
                    roff (* j dv)]
                (dotimes [l dv]
                  (let [rl (aget B (+ bRgate dvoff l))
                        old (if (> t 0)
                              (aget B (+ bS (- dkdvoff dkdv) roff l))
                              0.0)]
                    (aset B (+ bS dkdvoff roff l)
                          (+ (* (* gj rl) old)
                             (* kj (aget B (+ bV dvoff l)))))))))
            (dotimes [l dv]
              (let [val (loop [j 0 acc 0.0]
                          (if (< j dk)
                            (recur (inc j)
                                   (+ acc (* (aget B (+ bQ dkoff j))
                                             (aget B (+ bS dkdvoff (* j dv) l)))))
                            acc))]
                (aset B (+ bOPre dvoff l) val)
                (aset B (+ bOGated dvoff l) (* val (aget B (+ bSil dvoff l))))))
            (if (> dff 0)
              (do
                (dotimes [h dff]
                  (let [off (* h dv)]
                    (loop [l 0 aup (aget P (+ oBup h))
                           ag (aget P (+ oBgate h))]
                      (if (< l dv)
                        (let [ol (aget B (+ bOGated dvoff l))]
                          (recur (inc l)
                                 (+ aup (* (aget P (+ oWup (+ off l))) ol))
                                 (+ ag (* (aget P (+ oWgate (+ off l))) ol))))
                        (let [sg (native-sigmoid ag)]
                          (aset ffn-up h aup)
                          (aset ffn-gate h ag)
                          (aset ffn-h h (* ag sg aup)))))))
                (dotimes [l dv]
                  (loop [h 0 acc (aget P (+ oBdown l))]
                    (if (< h dff)
                      (recur (inc h)
                             (+ acc (* (aget P (+ oWdown (+ (* l dff) h)))
                                       (aget ffn-h h))))
                      (aset ffn-o l (+ (aget B (+ bOGated dvoff l)) acc))))))
              (dotimes [l dv]
                (aset ffn-o l (aget B (+ bOGated dvoff l)))))
            (let [sq (loop [l 0 s 0.0]
                       (if (< l dv)
                         (let [vv (aget ffn-o l)]
                           (recur (inc l) (+ s (* vv vv))))
                         s))
                  rms (Math/sqrt (+ 1e-5 (/ sq (double dv))))]
              (aset B (+ bRms t) rms)
              (dotimes [l dv]
                (aset B (+ bONorm dvoff l)
                      (* (aget P (+ oRms l))
                         (/ (aget ffn-o l) rms))))
              (dotimes [c V]
                (let [off (* c dv)]
                  (loop [l 0 acc (aget P (+ oBo c))]
                    (if (< l dv)
                      (recur (inc l)
                             (+ acc (* (aget P (+ oWo off l))
                                       (aget B (+ bONorm dvoff l)))))
                      (aset B (+ bLogits voff c) acc)))))
              (recur (inc t))))
          nil)))))
(defn- arr-slice ^doubles [^doubles buf ^long off ^long len]
  (let [a (double-array len)]
    (System/arraycopy buf off a 0 len)
    a))

(defn- validate-token! [^long tok ^long V]
  (when-not (and (>= tok 0) (< tok V))
    (throw (ex-info "token id out of range" {:token tok :vocab V}))))

(defn- validate-tokens! [^longs toks ^long V]
  (let [n (alength toks)]
    (dotimes [i n]
      (let [tok (aget toks i)]
        (when-not (and (>= tok 0) (< tok V))
          (throw (ex-info "token id out of range" {:index i :token tok :vocab V})))))))

(defn- validate-targets! [^longs tgts ^long V]
  (let [n (alength tgts)]
    (dotimes [i n]
      (let [tgt (aget tgts i)]
        (when (>= tgt V)
          (throw (ex-info "target id out of range" {:index i :target tgt :vocab V})))))))

(defn- softmax-inplace-region
  [^long V ^doubles probs]
  (native ^:hold-gc [^long V ^doubles probs]
    (let [mx (loop [i 0 m (aget probs 0)]
               (if (< i V)
                 (let [v (aget probs i)]
                   (recur (inc i) (if (> v m) v m)))
                 m))
          total (loop [i 0 s 0.0]
                  (if (< i V)
                    (let [z (- (aget probs i) mx)
                          ev (if (= z z) (Math/exp z) z)]
                      (aset probs i ev)
                      (recur (inc i) (+ s ev)))
                    s))]
      (dotimes [i V]
        (aset probs i (/ (aget probs i) total)))
      nil)))

(defn- softmax-loss-region ^double
  [^long V ^long T ^long bLogits ^long bProbs ^longs tgts ^doubles B]
  (native [^long V ^long T ^long bLogits ^long bProbs ^longs tgts ^doubles B]
    (loop [t 0 loss 0.0]
      (if (< t T)
        (let [voff (* t V)
              log-base (+ bLogits voff)
              prob-base (+ bProbs voff)
              mx (loop [i 0 m (aget B log-base)]
                   (if (< i V)
                     (let [v (aget B (+ log-base i))]
                       (recur (inc i) (if (> v m) v m)))
                     m))
              total (loop [i 0 s 0.0]
                      (if (< i V)
                        (let [z (- (aget B (+ log-base i)) mx)
                              ev (if (= z z) (Math/exp z) z)]
                          (aset B (+ prob-base i) ev)
                          (recur (inc i) (+ s ev)))
                        s))]
          (dotimes [i V]
            (aset B (+ prob-base i) (/ (aget B (+ prob-base i)) total)))
          (let [target (aget tgts t)]
            (if (>= target 0)
              (let [p (aget B (+ prob-base target))]
                (if (= p p)
                  (let [clamped (if (> p 1e-300) p 1e-300)]
                    (recur (inc t) (+ loss (- (Math/log clamped)))))
                  (recur (inc t) (+ loss p))))
              (recur (inc t) loss))))
        loss))))

(defn forward
  "Forward pass over a token sequence. Returns {:cache :loss :n-pred
  :final-state} where :loss is the sum of next-token cross-entropies
  (t -> t+1) over the sequence."
  [{:keys [vocab d-in d-k d-v conv-kernel d-ff params]} tokens]
  (let [V (long vocab) di (long d-in) dk (long d-k) dv (long d-v) K (long conv-kernel)
        dff (long (or d-ff 0))
        toks (if (instance? (Class/forName "[J") tokens) tokens (long-array (map long tokens)))
        T (alength toks)
        _ (validate-tokens! toks V)
        [poffs ptotal] (param-layout V di dk dv K dff)
        [boffs btotal] (buf-layout V di dk dv T)
        P (pack-params poffs ptotal params)
        B (zeros btotal)
        targets (let [a (long-array T)]
                  (dotimes [i T]
                    (aset a i (if (< (inc i) T) (aget toks (inc i)) -1)))
                  a)
        _ (forward-region V di dk dv K dff T toks targets P B)
        loss (softmax-loss-region V T (long (:logits boffs)) (long (:probs boffs))
                                  targets B)
        cache (if (pos? T)
                (let [^doubles ^:private B B]
                  (loop [t 0 acc (transient [])]
                    (if (< t T)
                      (let [eoff (* t di) dkoff (* t dk) dvoff (* t dv)
                            dkdvoff (* t dk dv) voff (* t V)
                            step {:token (aget toks t)
                                  :target (if (< (inc t) T) (aget toks (inc t)) -1)
                                  :emb (arr-slice B (+ (long (:emb boffs)) eoff) di)
                                  :e (arr-slice B (+ (long (:e boffs)) eoff) di)
                                  :q (arr-slice B (+ (long (:q boffs)) dkoff) dk)
                                  :k (arr-slice B (+ (long (:k boffs)) dkoff) dk)
                                  :v (arr-slice B (+ (long (:v boffs)) dvoff) dv)
                                  :z (arr-slice B (+ (long (:z boffs)) dkoff) dk)
                                  :g (arr-slice B (+ (long (:g boffs)) dkoff) dk)
                                  :zg (arr-slice B (+ (long (:zg boffs)) dvoff) dv)
                                  :sil (arr-slice B (+ (long (:sil boffs)) dvoff) dv)
                                  :S (arr-slice B (+ (long (:S boffs)) dkdvoff) (* dk dv))
                                  :rgate (arr-slice B (+ (long (:rgate boffs)) dvoff) dv)
                                  :o-pre (arr-slice B (+ (long (:o-pre boffs)) dvoff) dv)
                                  :o-gated (arr-slice B (+ (long (:o-gated boffs)) dvoff) dv)
                                  :rms (aget B (+ (long (:rms boffs)) t))
                                  :o (arr-slice B (+ (long (:o boffs)) dvoff) dv)
                                  :logits (arr-slice B (+ (long (:logits boffs)) voff) V)
                                  :probs (arr-slice B (+ (long (:probs boffs)) voff) V)}]
                        (recur (inc t) (conj! acc step)))
                      (persistent! acc))))
                [])
        final-state (let [a (zeros (* dk dv))]
                      (when (pos? T)
                        (System/arraycopy B (+ (long (:S boffs)) (* (dec T) dk dv))
                                          a 0 (* dk dv)))
                      a)]
    (with-meta
      {:cache cache
       :loss loss
       :n-pred (max 0 (dec T))
       :final-state final-state}
      {::tokens toks ::targets targets ::buffers B})))

(def ^:private stream-base-param-keys
  [:conv-k :conv-b :Wq :Wk :Wv :Wg :bg :Wz :bz :Wr :br :rms-g :bo])

(defn- stream-param-keys-for [^long dff]
  (if (pos? dff)
    (into stream-base-param-keys [:Wup :bup :Wgate :bgate :Wdown :bdown])
    stream-base-param-keys))

(defn- pack-stream-params ^doubles [V di dk dv K dff params]
  (let [ks (stream-param-keys-for dff)
        total (reduce (fn [^long acc k]
                        (+ acc (param-size k V di dk dv K dff)))
                      0 ks)
        a (double-array total)]
    (loop [ks ks off 0]
      (if (seq ks)
        (let [k (first ks)
              ^doubles src (get params k)
              sz (alength src)]
          (System/arraycopy src 0 a (long off) sz)
          (recur (next ks) (+ (long off) sz)))
        a))))

(defn- stream-region
  "One-token streaming GLA step. E and Wo are passed directly; the remaining
  parameters are packed in `P` in stream-param-keys order. Reads recurrent
  state Sold; writes Snew and logits into probs, using scratch for activations."
  [^long V ^long di ^long dk ^long dv ^long K ^long tok ^long dff
   ^longs rec ^doubles E ^doubles Wo ^doubles P
   ^doubles Sold ^doubles Snew ^doubles probs ^doubles scratch]
  (native ^{:specialize [V di dk dv K] :max-variants 16}
           [^long V ^long di ^long dk ^long dv ^long K ^long tok ^long dff
            ^longs rec ^doubles E ^doubles Wo ^doubles P
            ^doubles Sold ^doubles Snew ^doubles probs ^doubles scratch]
    (let [nrec (alength rec)
          oConvK 0
          oConvB (+ oConvK (* di K))
          oWq (+ oConvB di)
          oWk (+ oWq (* dk di))
          oWv (+ oWk (* dk di))
          oWg (+ oWv (* dv di))
          oBg (+ oWg (* dk di))
          oWz (+ oBg dk)
          oBz (+ oWz (* dv di))
          oWr (+ oBz dv)
          oBr (+ oWr (* dv di))
          oRms (+ oBr dv)
          oBo (+ oRms dv)
          oWup (+ oBo V)
          oBup (+ oWup (* dff dv))
          oWgate (+ oBup dff)
          oBgate (+ oWgate (* dff dv))
          oWdown (+ oBgate dff)
          oBdown (+ oWdown (* dv dff))
          sE 0
          sQ (+ sE di)
          sK (+ sQ dk)
          sG (+ sK dk)
          sV (+ sG dk)
          sZg (+ sV dv)
          sSil (+ sZg dv)
          sRgate (+ sSil dv)
          sOGated (+ sRgate dv)
          sONorm (+ sOGated dv)
          toff (* tok di)]
      ;; causal conv
      (dotimes [i di]
        (let [base (* i K)]
          (loop [l 0 acc (aget P (+ oConvB i))]
            (if (< l K)
              (let [acc (if (= l 0)
                          (+ acc (* (aget P (+ oConvK base l))
                                    (aget E (+ toff i))))
                          (if (<= l nrec)
                            (let [pt (aget rec (- nrec l))]
                              (+ acc (* (aget P (+ oConvK base l))
                                        (aget E (+ (* pt di) i)))))
                            acc))]
                (recur (inc l) acc))
              (aset scratch (+ sE i) acc)))))
      ;; projections
      (dotimes [j dk]
        (let [off (* j di)]
          (loop [i 0 aq 0.0 ak 0.0 aw 0.0]
            (if (< i di)
              (let [ei (aget scratch (+ sE i))]
                (recur (inc i)
                       (+ aq (* (aget P (+ oWq off i)) ei))
                       (+ ak (* (aget P (+ oWk off i)) ei))
                       (+ aw (* (aget P (+ oWg off i)) ei))))
              (do
                (aset scratch (+ sQ j) aq)
                (aset scratch (+ sK j) ak)
                (aset scratch (+ sG j) (native-sigmoid (+ aw (aget P (+ oBg j))))))))))
      (dotimes [l dv]
        (let [off (* l di)]
          (loop [i 0 av 0.0 az 0.0 ar 0.0]
            (if (< i di)
              (let [ei (aget scratch (+ sE i))]
                (recur (inc i)
                       (+ av (* (aget P (+ oWv off i)) ei))
                       (+ az (* (aget P (+ oWz off i)) ei))
                       (+ ar (* (aget P (+ oWr off i)) ei))))
              (let [zl (+ az (aget P (+ oBz l)))
                    sg (native-sigmoid zl)]
                (aset scratch (+ sV l) av)
                (aset scratch (+ sZg l) zl)
                (aset scratch (+ sSil l) (* zl sg))
                (aset scratch (+ sRgate l)
                      (native-sigmoid (+ ar (aget P (+ oBr l))))))))))
      ;; recurrence
      (dotimes [j dk]
        (let [gj (aget scratch (+ sG j))
              kj (aget scratch (+ sK j))
              off (* j dv)]
          (dotimes [l dv]
            (aset Snew (+ off l)
                  (+ (* (* gj (aget scratch (+ sRgate l)))
                        (aget Sold (+ off l)))
                     (* kj (aget scratch (+ sV l))))))))
      (let [silm (aget scratch sSil)
            ffn-h (double-array (if (> dff 0) dff 1))
            ffn-o (double-array dv)]
        (dotimes [l dv]
          (let [val (loop [j 0 acc 0.0]
                      (if (< j dk)
                        (recur (inc j)
                               (+ acc (* (aget scratch (+ sQ j))
                                         (aget Snew (+ (* j dv) l)))))
                        acc))]
            (aset scratch (+ sOGated l) (* val (aget scratch (+ sSil l))))))
        (if (> dff 0)
          (do
            (dotimes [h dff]
              (let [off (* h dv)]
                (loop [l 0 aup (aget P (+ oBup h))
                       ag (aget P (+ oBgate h))]
                  (if (< l dv)
                    (let [ol (aget scratch (+ sOGated l))]
                      (recur (inc l)
                             (+ aup (* (aget P (+ oWup (+ off l))) ol))
                             (+ ag (* (aget P (+ oWgate (+ off l))) ol))))
                    (let [sg (native-sigmoid ag)]
                      (aset ffn-h h (* ag sg aup)))))))
            (dotimes [l dv]
              (loop [h 0 acc (aget P (+ oBdown l))]
                (if (< h dff)
                  (recur (inc h)
                         (+ acc (* (aget P (+ oWdown (+ (* l dff) h)))
                                   (aget ffn-h h))))
                  (aset ffn-o l (+ (aget scratch (+ sOGated l)) acc))))))
          (dotimes [l dv]
            (aset ffn-o l (aget scratch (+ sOGated l)))))
        (let [sq (loop [l 0 s 0.0]
                   (if (< l dv)
                     (let [vv (aget ffn-o l)]
                       (recur (inc l) (+ s (* vv vv))))
                     s))
              rms (Math/sqrt (+ 1e-5 (/ sq (double dv))))]
          (dotimes [l dv]
            (aset scratch (+ sONorm l)
                  (* (aget P (+ oRms l))
                     (/ (aget ffn-o l) rms))))
          (dotimes [c V]
            (let [off (* c dv)]
              (loop [l 0 acc (aget P (+ oBo c))]
                (if (< l dv)
                  (recur (inc l)
                         (+ acc (* (aget Wo (+ off l))
                                   (aget scratch (+ sONorm l)))))
                  (aset probs c acc)))))
          nil)))))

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
  [{:keys [^long vocab ^long d-in ^long d-k ^long d-v ^long conv-kernel params d-ff]} state ^long tok]
  (let [V (long vocab) di (long d-in) dk (long d-k) dv (long d-v) K (long conv-kernel)
        dff (long (or d-ff 0))]
    (validate-token! tok V)
    (let [^doubles S (:S state)
          recent (:recent state)
          nrec (count recent)
          rec (let [a (long-array nrec)]
                (dotimes [i nrec] (aset a i (long (nth recent i))))
                a)
          P (pack-stream-params V di dk dv K dff params)
          Snew (zeros (* dk dv))
          probs (zeros V)
          scratch (zeros (+ di (* 3 dk) (* 6 dv)))]
      (stream-region V di dk dv K tok dff rec
                     ^doubles (:E params) ^doubles (:Wo params) P
                     S Snew probs scratch)
      (softmax-inplace-region V probs)
      {:S Snew
       :recent (if (> K 1)
                 (vec (take-last (dec K) (conj recent tok)))
                 [])
       :probs probs})))

(defn- backward-region
  "Backprop through the flat forward buffer B. Accumulates gradients into
  the packed gradient array G; dsA/dsB are alternating scratch buffers for
  the recurrent state gradient carry."
  [^long V ^long di ^long dk ^long dv ^long K ^long dff ^long T ^double inv-n
   ^longs toks ^longs tgts ^doubles P ^doubles B ^doubles G ^doubles rms-g ^doubles dS-carry]
  (native ^{:specialize [V di dk dv K T] :max-variants 16}
           [^long V ^long di ^long dk ^long dv ^long K ^long dff ^long T ^double inv-n
            ^longs toks ^longs tgts ^doubles P ^doubles B ^doubles G ^doubles rms-g ^doubles dS-carry]
    (let [dkdv (* dk dv)
          oE 0
          oConvK (* V di)
          oConvB (+ oConvK (* di K))
          oWq (+ oConvB di)
          oWk (+ oWq (* dk di))
          oWv (+ oWk (* dk di))
          oWg (+ oWv (* dv di))
          oBg (+ oWg (* dk di))
          oWz (+ oBg dk)
          oBz (+ oWz (* dv di))
          oWr (+ oBz dv)
          oBr (+ oWr (* dv di))
          oRms (+ oBr dv)
          oWo (+ oRms dv)
          oBo (+ oWo (* V dv))
          oWup (+ oBo V)
          oBup (+ oWup (* dff dv))
          oWgate (+ oBup dff)
          oBgate (+ oWgate (* dff dv))
          oWdown (+ oBgate dff)
          oBdown (+ oWdown (* dv dff))
          bEmb 0
          bE (+ bEmb (* T di))
          bQ (+ bE (* T di))
          bK (+ bQ (* T dk))
          bV (+ bK (* T dk))
          bZ (+ bV (* T dv))
          bG (+ bZ (* T dk))
          bZg (+ bG (* T dk))
          bSil (+ bZg (* T dv))
          bS (+ bSil (* T dv))
          bRgate (+ bS (* T dkdv))
          bOPre (+ bRgate (* T dv))
          bOGated (+ bOPre (* T dv))
          bONorm (+ bOGated (* T dv))
          bRms (+ bONorm (* T dv))
          bLogits (+ bRms T)
          bProbs (+ bLogits (* T V))
          do (double-array dv)
          rgate (double-array dv)
          dS-prev (double-array dkdv)
          do-pre (double-array dv)
          dgate-z (double-array dv)
          dq (double-array dk)
          dg (double-array dk)
          dk-vec (double-array dk)
          dv-vec (double-array dv)
          dr (double-array dv)
          dz (double-array dk)
          dzr (double-array dv)
          d-e (double-array di)
          dS (double-array dkdv)
          ffn-up (double-array (if (> dff 0) dff 1))
          ffn-gate (double-array (if (> dff 0) dff 1))
          ffn-h (double-array (if (> dff 0) dff 1))
          ffn-dh (double-array (if (> dff 0) dff 1))
          ffn-dup (double-array (if (> dff 0) dff 1))
          ffn-dgate (double-array (if (> dff 0) dff 1))
          ffn-o (double-array dv)]
      (loop [t (dec T)]
        (if (>= t 0)
          (let [dkoff (* t dk)
                dvoff (* t dv)
                dkdvoff (* t dkdv)
                voff (* t V)
                eoff (* t di)
                target (aget tgts t)
                prevSoff (+ bS (- dkdvoff dkdv))]
            (dotimes [l dv]
              (aset dv-vec l 0.0)
              (aset dr l 0.0))
            (dotimes [i di]
              (aset d-e i 0.0))
            (dotimes [l dv]
              (aset rgate l (aget B (+ bRgate dvoff l))))
            ;; readout gradients
            (if (>= target 0)
              (do
                (dotimes [c V]
                  (let [p (aget B (+ bProbs voff c))
                        dl (if (= c target)
                             (* inv-n (- p 1.0))
                             (* inv-n p))]
                    (aset G (+ oBo c) (+ (aget G (+ oBo c)) dl))
                    (if (not= dl 0.0)
                      (let [off (* c dv)]
                        (dotimes [l dv]
                          (aset G (+ oWo off l)
                                (+ (aget G (+ oWo off l))
                                   (* dl (aget B (+ bONorm dvoff l))))))))))
                (dotimes [l dv]
                  (loop [c 0 acc 0.0]
                    (if (< c V)
                      (let [p (aget B (+ bProbs voff c))
                            dl (if (= c target)
                                 (* inv-n (- p 1.0))
                                 (* inv-n p))]
                        (recur (inc c)
                               (+ acc (* dl (aget P (+ oWo (* c dv) l))))))
                      (aset do l acc)))))
              (dotimes [l dv]
                (loop [c 0 acc 0.0]
                  (if (< c V)
                    (recur (inc c)
                           (+ acc (* 0.0 (aget P (+ oWo (* c dv) l)))))
                    (aset do l acc)))))
            ;; SwiGLU FFN forward recompute (needed for RMSNorm input and grads)
            (if (> dff 0)
              (do
                (dotimes [h dff]
                  (let [off (* h dv)]
                    (loop [l 0 aup (aget P (+ oBup h))
                           ag (aget P (+ oBgate h))]
                      (if (< l dv)
                        (let [ol (aget B (+ bOGated dvoff l))]
                          (recur (inc l)
                                 (+ aup (* (aget P (+ oWup (+ off l))) ol))
                                 (+ ag (* (aget P (+ oWgate (+ off l))) ol))))
                        (let [sg (native-sigmoid ag)]
                          (aset ffn-up h aup)
                          (aset ffn-gate h ag)
                          (aset ffn-h h (* ag sg aup)))))))
                (dotimes [l dv]
                  (loop [h 0 acc (aget P (+ oBdown l))]
                    (if (< h dff)
                      (recur (inc h)
                             (+ acc (* (aget P (+ oWdown (+ (* l dff) h)))
                                       (aget ffn-h h))))
                      (aset ffn-o l (+ (aget B (+ bOGated dvoff l)) acc))))))
              (dotimes [l dv]
                (aset ffn-o l (aget B (+ bOGated dvoff l)))))
            ;; RMSNorm backward
            (let [rms (aget B (+ bRms t))
                  inv-r (/ 1.0 rms)
                  dot (loop [j 0 s 0.0]
                        (if (< j dv)
                          (recur (inc j)
                                 (+ s (* (aget do j) (aget rms-g j)
                                         (aget ffn-o j))))
                          s))]
              (dotimes [l dv]
                (let [og (aget ffn-o l)]
                  (aset G (+ oRms l)
                        (+ (aget G (+ oRms l)) (* (aget do l) og inv-r)))
                  (aset do l
                        (- (* (aget rms-g l) inv-r (aget do l))
                           (/ (* og dot) (* (double dv) (double rms) (double rms) (double rms))))))))
            ;; SwiGLU FFN backward
            (if (> dff 0)
              (do
                (dotimes [h dff] (aset ffn-dh h 0.0))
                (dotimes [l dv]
                  (let [dl (aget do l)]
                    (aset G (+ oBdown l) (+ (aget G (+ oBdown l)) dl))
                    (loop [h 0]
                      (if (< h dff)
                        (let [hh (aget ffn-h h)
                              off (+ oWdown (+ (* l dff) h))]
                          (aset G off (+ (aget G off) (* dl hh)))
                          (aset ffn-dh h (+ (aget ffn-dh h)
                                            (* (aget P off) dl)))
                          (recur (inc h)))
                        nil))))
                (dotimes [h dff]
                  (let [g (aget ffn-gate h)
                        sg (native-sigmoid g)
                        dh (aget ffn-dh h)
                        du (* dh (* g sg))
                        dg (* (* dh (aget ffn-up h))
                              (* sg (+ 1.0 (* g (- 1.0 sg)))))]
                    (aset ffn-dup h du)
                    (aset ffn-dgate h dg)
                    (aset G (+ oBup h) (+ (aget G (+ oBup h)) du))
                    (aset G (+ oBgate h) (+ (aget G (+ oBgate h)) dg))))
                (dotimes [h dff]
                  (let [du (aget ffn-dup h)
                        offbase (* h dv)]
                    (dotimes [l dv]
                      (let [off (+ offbase l)
                            ol (aget B (+ bOGated dvoff l))]
                        (aset G (+ oWup off) (+ (aget G (+ oWup off)) (* du ol)))
                        (aset do l (+ (aget do l) (* (aget P (+ oWup off)) du)))))))
                (dotimes [h dff]
                  (let [dg (aget ffn-dgate h)
                        offbase (* h dv)]
                    (dotimes [l dv]
                      (let [off (+ offbase l)
                            ol (aget B (+ bOGated dvoff l))]
                        (aset G (+ oWgate off) (+ (aget G (+ oWgate off)) (* dg ol)))
                        (aset do l (+ (aget do l) (* (aget P (+ oWgate off)) dg))))))))
              nil)
            ;; silu backward
            (dotimes [l dv]
              (let [zl (aget B (+ bZg dvoff l))
                    sg (native-sigmoid zl)]
                (aset do-pre l (* (aget do l) (aget B (+ bSil dvoff l))))
                (let [dzl (* (* (* (aget do l) (aget B (+ bOPre dvoff l))) sg)
                             (+ 1.0 (* zl (- 1.0 sg))))]
                  (aset dgate-z l dzl)
                  (aset G (+ oBz l) (+ (aget G (+ oBz l)) dzl)))))
            ;; recurrence backward
            (let [soff (+ bS dkdvoff)]
              (dotimes [j dk]
                (let [qj (aget B (+ bQ dkoff j))
                      off (* j dv)]
                  (loop [l 0 acc 0.0]
                    (if (< l dv)
                      (let [sl (aget B (+ soff off l))
                            dp (aget do-pre l)]
                        (aset dS (+ off l)
                              (+ (aget dS-carry (+ off l)) (* qj dp)))
                        (recur (inc l) (+ acc (* dp sl))))
                      (aset dq j acc))))))
              (dotimes [j dk]
                (let [off (* j dv)
                      gj (aget B (+ bG dkoff j))
                      kj (aget B (+ bK dkoff j))]
                  (loop [l 0 a-g 0.0 a-k 0.0]
                    (if (< l dv)
                      (let [ds (aget dS (+ off l))
                            rl (aget rgate l)
                            sp (if (> t 0)
                                 (aget B (+ prevSoff off l))
                                 0.0)]
                        (aset dv-vec l (+ (aget dv-vec l) (* ds kj)))
                        (aset dr l (+ (aget dr l) (* (* ds gj) sp)))
                        (recur (inc l)
                               (+ a-g (* (* ds rl) sp))
                               (+ a-k (* ds (aget B (+ bV dvoff l))))))
                      (do (aset dg j a-g)
                          (aset dk-vec j a-k))))))
              (dotimes [j dk]
                (let [off (* j dv)
                      gj (aget B (+ bG dkoff j))]
                  (dotimes [l dv]
                    (let [val (* gj (aget rgate l) (aget dS (+ off l)))]
                      (aset dS-prev (+ off l) val)))))
            ;; gate derivatives
            (dotimes [j dk]
              (let [gj (aget B (+ bG dkoff j))
                    dzj (* (* (aget dg j) gj) (- 1.0 gj))]
                (aset dz j dzj)
                (aset G (+ oBg j) (+ (aget G (+ oBg j)) dzj))))
            (dotimes [l dv]
              (let [rl (aget rgate l)
                    dzrl (* (* (aget dr l) rl) (- 1.0 rl))]
                (aset dzr l dzrl)
                (aset G (+ oBr l) (+ (aget G (+ oBr l)) dzrl))))
            ;; input projections backward
            (dotimes [j dk]
              (let [off (* j di)
                    dqj (aget dq j)
                    dkj (aget dk-vec j)
                    dzj (aget dz j)]
                (dotimes [i di]
                  (let [ei (aget B (+ bE eoff i))]
                    (aset G (+ oWq off i) (+ (aget G (+ oWq off i)) (* dqj ei)))
                    (aset G (+ oWk off i) (+ (aget G (+ oWk off i)) (* dkj ei)))
                    (aset G (+ oWg off i) (+ (aget G (+ oWg off i)) (* dzj ei)))
                    (aset d-e i
                          (+ (+ (+ (aget d-e i)
                                   (* (aget P (+ oWq off i)) dqj))
                                (* (aget P (+ oWk off i)) dkj))
                             (* (aget P (+ oWg off i)) dzj)))))))
            (dotimes [l dv]
              (let [off (* l di)
                    dvl (aget dv-vec l)
                    dzl (aget dgate-z l)
                    dzrl (aget dzr l)]
                (dotimes [i di]
                  (let [ei (aget B (+ bE eoff i))]
                    (aset G (+ oWv off i) (+ (aget G (+ oWv off i)) (* dvl ei)))
                    (aset G (+ oWz off i) (+ (aget G (+ oWz off i)) (* dzl ei)))
                    (aset G (+ oWr off i) (+ (aget G (+ oWr off i)) (* dzrl ei)))
                    (aset d-e i
                          (+ (+ (+ (aget d-e i)
                                   (* (aget P (+ oWv off i)) dvl))
                                (* (aget P (+ oWz off i)) dzl))
                             (* (aget P (+ oWr off i)) dzrl)))))))
            ;; causal conv backward
            (dotimes [i di]
              (let [dei (aget d-e i)]
                (aset G (+ oConvB i) (+ (aget G (+ oConvB i)) dei))
                (dotimes [l K]
                  (let [t2 (- t l)]
                    (if (>= t2 0)
                      (let [past-tok (aget toks t2)
                            pv (aget P (+ oE (* past-tok di) i))]
                        (aset G (+ oConvK (* i K) l)
                              (+ (aget G (+ oConvK (* i K) l)) (* dei pv)))
                        (aset G (+ oE (* past-tok di) i)
                              (+ (aget G (+ oE (* past-tok di) i))
                                 (* dei (aget P (+ oConvK (* i K) l))))))
                      nil)))))
            (dotimes [idx dkdv]
              (aset dS-carry idx (aget dS-prev idx)))
            (recur (dec t)))
          nil)))))

(defn- buf-stride ^long [k ^long V ^long di ^long dk ^long dv]
  (case k
    :emb di
    :e di
    :q dk
    :k dk
    :v dv
    :z dk
    :g dk
    :zg dv
    :sil dv
    :S (* dk dv)
    :rgate dv
    :o-pre dv
    :o-gated dv
    :o dv
    :rms 1
    :logits V
    :probs V))

(defn- reconstruct-buffers ^doubles
  [cache ^long T ^long V ^long di ^long dk ^long dv]
  (let [[boffs btotal] (buf-layout V di dk dv T)
        B (zeros btotal)]
    (dotimes [t T]
      (let [step (nth cache t)]
        (doseq [k buf-keys]
          (let [off (long (get boffs k))
                stride (buf-stride k V di dk dv)]
            (if (= k :rms)
              (aset B (+ off t) (double (:rms step)))
              (System/arraycopy ^doubles (get step k) 0 B
                                (+ off (* t stride)) stride))))))
    B))

(defn backward
  "Gradients of the mean cross-entropy loss w.r.t. every parameter."
  [{:keys [vocab d-in d-k d-v conv-kernel d-ff params]} fwd]
  (let [V (long vocab) di (long d-in) dk (long d-k) dv (long d-v) K (long conv-kernel)
        dff (long (or d-ff 0))
        cache (:cache fwd)
        T (count cache)
        toks (long-array T)
        tgts (long-array T)
        _ (dotimes [t T]
            (let [step (nth cache t)]
              (aset toks t (long (:token step)))
              (aset tgts t (long (:target step)))))
        _ (validate-tokens! toks V)
        _ (validate-targets! tgts V)
        fmeta (meta fwd)
        B (if-let [b (::buffers fmeta)]
            b
            (reconstruct-buffers cache T V di dk dv))
        inv-n (/ 1.0 (double (max 1 (long (:n-pred fwd)))))
        [poffs ptotal] (param-layout V di dk dv K dff)
        P (pack-params poffs ptotal params)
        G (zeros ptotal)
        rms-g (:rms-g params)
        dS-carry (zeros (* dk dv))]
    (backward-region V di dk dv K dff T inv-n toks tgts P B G rms-g dS-carry)
    (let [grads (transient {})]
      (doseq [k (param-keys-for dff)]
        (let [sz (param-size k V di dk dv K dff)
              off (long (get poffs k))
              a (zeros sz)]
          (System/arraycopy G off a 0 sz)
          (conj! grads [k a])))
      (persistent! grads))))

(defn- adam-kernel!
  [^long n ^double lr ^double beta1 ^double beta2 ^double b1t ^double b2t
   ^double eps ^double wd ^boolean decay ^doubles p ^doubles gr ^doubles m ^doubles v]
  (native ^:hold-gc [^long n ^double lr ^double beta1 ^double beta2 ^double b1t ^double b2t
                     ^double eps ^double wd ^boolean decay ^doubles p ^doubles gr ^doubles m ^doubles v]
    (let [om1 (- 1.0 beta1)
          om2 (- 1.0 beta2)
          lrwd (- 1.0 (* lr wd))]
      (dotimes [i n]
        (let [g (aget gr i)
              mi (+ (* beta1 (aget m i)) (* om1 g))
              vi (+ (* beta2 (aget v i)) (* om2 g g))]
          (aset m i mi)
          (aset v i vi)
          (let [mh (/ mi b1t)
                vh (/ vi b2t)
                p1 (- (aget p i) (* lr (/ mh (+ (Math/sqrt vh) eps))))]
            (if (and decay (> wd 0.0))
              (aset p i (* p1 lrwd))
              (aset p i p1))))))))

(defn- adam-step!
  [{:keys [params opt] :as model} grads
   {:keys [lr beta1 beta2 eps weight-decay]
    :or {lr 0.05 beta1 0.9 beta2 0.999 eps 1e-8 weight-decay 0.0}}]
  (let [t (inc (long (:step model)))
        b1 (double beta1) b2 (double beta2)
        b1t (- 1.0 (Math/pow b1 t))
        b2t (- 1.0 (Math/pow b2 t))
        lr (double lr) wd (double weight-decay) eps (double eps)
        decay-keys #{:E :conv-k :Wq :Wk :Wv :Wg :Wz :Wr :Wo :Wup :Wgate :Wdown}]
    (doseq [k (keys params)]
      (let [^doubles p (get params k)
            ^doubles gr (get grads k)
            ^doubles m (get-in opt [k :m])
            ^doubles v (get-in opt [k :v])]
        (adam-kernel! (alength p) lr b1 b2 b1t b2t eps wd
                      (contains? decay-keys k) p gr m v)))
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
