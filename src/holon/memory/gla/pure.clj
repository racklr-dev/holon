(ns holon.memory.gla.pure
  "Pure-Jolt reference implementation of the GLA block (no jolt.native
  regions), including the optional SwiGLU FFN and causal sliding-window
  branch. Forward, backward and AdamW share the model map and parameter
  arrays with holon.memory.gla; used for equality tests and as the native
  performance baseline.")

(set! *unchecked-math* true)

(defn- zeros ^doubles [^long n] (double-array n))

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

(defn- qk-activate ^double [^double x ^long mode]
  (if (= mode 0) x
      (if (= mode 1) (if (< x 0.0) 0.0 x) (sigmoid x))))

(defn- rms-arr ^double [^doubles arr ^long off ^long dv]
  (let [sq (loop [l 0 s 0.0]
             (if (< l dv)
               (let [vv (aget arr (+ off l))]
                 (recur (inc l) (+ s (* vv vv))))
               s))]
    (Math/sqrt (+ 1e-5 (/ sq (double dv))))))

(defn- linear-readout-vals [q Snew dk dv]
  (let [out (double-array dv)]
    (dotimes [j dk]
      (let [qj (aget q j)
            row (* (long j) dv)]
        (dotimes [l dv]
          (aset out l (+ (aget out l) (* qj (aget Snew (+ row l))))))))
    out))

(defn- branch-readout-vals
  [{:keys [q Snew o-swa dk dv W bnorm? norm-gla-g norm-swa-g]}]
  (let [lin (linear-readout-vals q Snew dk dv)
        rlin (if bnorm? (rms-arr lin 0 dv) 1.0)
        rswa (if (and bnorm? (pos? W)) (rms-arr o-swa 0 dv) 1.0)
        out (double-array dv)]
    (dotimes [l dv]
      (let [lv (aget lin l)
            sv (if (pos? W) (aget o-swa l) 0.0)]
        (aset out l (if bnorm?
                      (+ (* lv (/ 1.0 rlin) (aget ^doubles norm-gla-g l))
                         (if (pos? W)
                           (* sv (/ 1.0 rswa) (aget ^doubles norm-swa-g l))
                           0.0))
                      (if (pos? W) (+ lv sv) lv)))))
    out))

(defn- qk-row-vals [ctx j]
  (let [{:keys [di e Wq Wk Wg bg tied?]} ctx
        off (* (long j) (long di))]
    (loop [i 0 aq 0.0 ak 0.0 aw 0.0]
      (if (< i di)
        (let [ei (aget e i)]
          (recur (inc i)
                 (+ aq (* (aget Wq (+ off i)) ei))
                 (+ ak (* (aget Wk (+ off i)) ei))
                 (if tied? aw (+ aw (* (aget Wg (+ off i)) ei)))))
        [aq ak aw]))))

(defn- write-qk-row! [ctx j]
  (let [{:keys [q kk z g tied? kmode qkmode bg]} ctx
        [aq ak aw] (qk-row-vals ctx j)
        kv (if tied? (qk-activate ak kmode) (qk-activate ak qkmode))]
    (aset q j (qk-activate aq qkmode))
    (aset kk j kv)
    (if tied?
      (do (aset z j ak) (aset g j (- 1.0 kv)))
      (let [zv (+ aw (aget bg j))]
        (aset z j zv)
        (aset g j (sigmoid zv))))))

(defn- write-qk! [ctx]
  (dotimes [j (:dk ctx)] (write-qk-row! ctx j)))

(defn- vr-row-vals [ctx l]
  (let [{:keys [di e Wv Wz Wr tied?]} ctx
        off (* (long l) (long di))]
    (loop [i 0 av 0.0 az 0.0 ar 0.0]
      (if (< i di)
        (let [ei (aget e i)]
          (recur (inc i)
                 (+ av (* (aget Wv (+ off i)) ei))
                 (+ az (* (aget Wz (+ off i)) ei))
                 (if tied? ar (+ ar (* (aget Wr (+ off i)) ei)))))
        [av az ar]))))

(defn- write-vr-row! [ctx l]
  (let [{:keys [v zg sil rgate bz br tied?]} ctx
        [av az ar] (vr-row-vals ctx l)
        zl (+ az (aget bz l))]
    (aset v l av)
    (aset zg l zl)
    (aset sil l (* zl (sigmoid zl)))
    (aset rgate l (if tied? 1.0 (sigmoid (+ ar (aget br l)))))))

(defn- write-vr! [ctx]
  (dotimes [l (:dv ctx)] (write-vr-row! ctx l)))

(defn- dot-off ^double [^doubles a ^doubles b ^long off ^long n]
  (reduce (fn [acc i]
            (+ acc (* (aget a (long i)) (aget b (+ off (long i))))))
          0.0 (range n)))

(defn- proj-vec ^doubles [^doubles W ^doubles e ^long rows ^long cols]
  (let [out (double-array rows)]
    (dotimes [r rows]
      (let [off (* r cols)]
        (aset out r (dot-off e W off cols))))
    out))

(defn- swa-rawscores
  [{:keys [qa ks t W dswa b-lag sink-k ns]}]
  (let [nwin (if (>= (inc (long t)) W) W (inc (long t)))
        inv (/ 1.0 (Math/sqrt (double dswa)))
        out (double-array (+ nwin ns))]
    (dotimes [lag nwin]
      (aset out lag
            (+ (* inv (dot-off qa ^doubles (nth ks (- (long t) (long lag))) 0 dswa))
               (aget ^doubles b-lag lag))))
    (dotimes [s ns]
      (aset out (+ nwin s)
            (* inv (dot-off qa ^doubles sink-k (* s dswa) dswa))))
    out))

(defn- window-val ^double [ctx ^long l]
  (let [{:keys [alphas vs t nwin]} ctx
        ^doubles alphas alphas]
    (loop [lag 0 s 0.0]
      (if (< lag nwin)
        (let [^doubles v-s (nth vs (- (long t) (long lag)))]
          (recur (inc lag) (+ s (* (aget alphas lag) (aget v-s l)))))
        s))))

(defn- sink-val ^double [ctx ^long l]
  (let [{:keys [alphas sink-v dv ns nwin]} ctx]
    (loop [si 0 s 0.0]
      (if (< si ns)
        (recur (inc si)
               (+ s (* (aget ^doubles alphas (+ nwin si))
                       (aget ^doubles sink-v (+ (* si dv) l)))))
        s))))

(defn- swa-values ^doubles [ctx]
  (let [dv (long (:dv ctx))
        out (double-array dv)]
    (dotimes [l dv]
      (aset out l (+ (window-val ctx l) (sink-val ctx l))))
    out))

(defn forward
  "Pure-Jolt forward pass. Returns the same {:cache :loss :n-pred
  :final-state} shape as holon.memory.gla/forward."
  [{:keys [vocab d-in d-k d-v conv-kernel d-ff swa-window d-swa
           branch-norm qk-activation gate-mode tied-gate-activation
           swa-sinks params]} tokens]
  (let [V (long vocab) di (long d-in) dk (long d-k) dv (long d-v)
        K (long conv-kernel)
        dff (long (or d-ff 0))
        W (long (or swa-window 0))
        dswa (long (or d-swa dv))
        ns (long (or swa-sinks 0))
        bnorm? (boolean branch-norm)
        tied? (= :tied (or gate-mode :independent))
        kmode (if (= :relu (or tied-gate-activation :sigmoid)) 1 2)
        qkmode (case (or qk-activation :none) :none 0 :relu 1 :sigmoid 2
                 (throw (ex-info "invalid qk-activation"
                                 {:qk-activation qk-activation})))
        ^doubles norm-gla-g (when bnorm? (:norm-gla-g params))
        ^doubles norm-swa-g (when (and bnorm? (pos? W)) (:norm-swa-g params))
        toks (if (instance? (Class/forName "[J") tokens) tokens (long-array (map long tokens)))
        T (alength toks)
        ^doubles E (:E params) ^doubles conv-k (:conv-k params) ^doubles conv-b (:conv-b params)
        ^doubles Wq (:Wq params) ^doubles Wk (:Wk params) ^doubles Wv (:Wv params)
        ^doubles Wg (when-not tied? (:Wg params))
        ^doubles bg (when-not tied? (:bg params))
        ^doubles Wz (:Wz params) ^doubles bz (:bz params)
        ^doubles Wr (when-not tied? (:Wr params))
        ^doubles br (when-not tied? (:br params))
        ^doubles rms-g (:rms-g params) ^doubles Wo (:Wo params) ^doubles bo (:bo params)
        ^doubles Wup (when (pos? dff) (:Wup params))
        ^doubles bup (when (pos? dff) (:bup params))
        ^doubles Wgate (when (pos? dff) (:Wgate params))
        ^doubles bgate (when (pos? dff) (:bgate params))
        ^doubles Wdown (when (pos? dff) (:Wdown params))
        ^doubles bdown (when (pos? dff) (:bdown params))
        ^doubles Wqa (when (pos? W) (:Wqa params))
        ^doubles Wka (when (pos? W) (:Wka params))
        ^doubles Wva (when (pos? W) (:Wva params))
        ^doubles b-lag (when (pos? W) (:b_lag params))
        ^doubles sink-k (when (and (pos? W) (pos? ns)) (:swa-sink-k params))
        ^doubles sink-v (when (and (pos? W) (pos? ns)) (:swa-sink-v params))
        S (zeros (* dk dv))
        swa-ks (volatile! [])
        swa-vs (volatile! [])
        result
        (loop [t 0 S S loss 0.0 cache (transient [])]
            (if (< t T)
              (let [tok (aget toks t)
                    emb (double-array di)
                    _ (System/arraycopy E (* tok di) emb 0 di)
                    e (double-array di)]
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
                      zg (double-array dv) sil (double-array dv)
                      rgate (double-array dv)]
                  (let [pctx {:di di :dk dk :dv dv :e e :q q :kk kk :v v
                              :z z :g g :zg zg :sil sil :rgate rgate
                              :Wq Wq :Wk Wk :Wv Wv :Wg Wg :bg bg
                              :Wz Wz :bz bz :Wr Wr :br br
                              :tied? tied? :kmode kmode :qkmode qkmode}]
                    (write-qk! pctx)
                    (write-vr! pctx))
                  (let [Snew (zeros (* dk dv))]
                    (dotimes [j dk]
                      (let [gj (aget g j) kj (aget kk j) off (* (long j) dv)]
                        (dotimes [l dv]
                          (aset Snew (+ off l)
                                (+ (* gj (if tied? 1.0 (aget rgate l))
                                        (aget S (+ off l)))
                                   (* kj (aget v l)))))))
                    (let [o-pre (double-array dv)
                          o (double-array dv)
                          ^doubles qa (when (pos? W) (proj-vec Wqa e dswa di))
                          ^doubles ka (when (pos? W) (proj-vec Wka e dswa di))
                          ^doubles va (when (pos? W) (proj-vec Wva e dv di))
                          ^doubles o-swa
                          (when (pos? W)
                            (vswap! swa-ks conj ka)
                            (vswap! swa-vs conj va)
                            (let [alphas (softmax
                                          (swa-rawscores
                                           {:qa qa :ks @swa-ks :t t :W W
                                            :dswa dswa :b-lag b-lag
                                            :sink-k sink-k :ns ns}))]
                              (swa-values
                               {:alphas alphas :vs @swa-vs :sink-v sink-v
                                :t t :dv dv :ns ns
                                :nwin (if (>= (inc t) W) W (inc t))})))]
                      (let [^doubles vals
                            (branch-readout-vals
                             {:q q :Snew Snew :o-swa o-swa :dk dk :dv dv :W W
                              :bnorm? bnorm? :norm-gla-g norm-gla-g
                              :norm-swa-g norm-swa-g})]
                        (dotimes [l dv]
                          (let [val (aget vals l)]
                            (aset o-pre l val)
                            (aset o l (* val (aget sil l))))))
                      (let [^doubles ffn-o
                            (if (pos? dff)
                              (let [up (double-array dff)
                                    gate (double-array dff)
                                    h (double-array dff)
                                    o-ffn (double-array dv)]
                                (dotimes [hh dff]
                                  (let [off (* (long hh) dv)]
                                    (loop [l 0 aup (aget bup hh) ag (aget bgate hh)]
                                      (if (< l dv)
                                        (let [ol (aget o l)]
                                          (recur (inc l)
                                                 (+ aup (* (aget Wup (+ off l)) ol))
                                                 (+ ag (* (aget Wgate (+ off l)) ol))))
                                        (let [sg (sigmoid ag)]
                                          (aset up hh aup)
                                          (aset gate hh ag)
                                          (aset h hh (* ag sg aup)))))))
                                (dotimes [l dv]
                                  (loop [hh 0 acc (aget bdown l)]
                                    (if (< hh dff)
                                      (recur (inc hh)
                                             (+ acc (* (aget Wdown (+ (* (long l) dff) hh))
                                                       (aget h hh))))
                                      (aset o-ffn l (+ (aget o l) acc)))))
                                o-ffn)
                              (let [a (double-array dv)]
                                (System/arraycopy o 0 a 0 dv)
                                a))
                            sq (loop [l 0 s 0.0]
                                 (if (< l dv)
                                   (let [vv (aget ffn-o l)]
                                     (recur (inc l) (+ s (* vv vv))))
                                   s))
                            rms (Math/sqrt (+ 1e-5 (/ sq (double dv))))
                            o-norm (double-array dv)]
                        (dotimes [l dv]
                          (aset o-norm l (* (aget rms-g l) (/ (aget ffn-o l) rms))))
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
                                            0.0)
                                step-map (cond-> {:token tok :target target :emb emb :e e
                                                  :q q :k kk :v v :z z :g g :zg zg :sil sil
                                                  :S Snew :rgate rgate :o-pre o-pre :o-gated o
                                                  :rms rms :o o-norm :logits logits :probs probs}
                                           (pos? W) (assoc :q-swa qa :k-swa ka :v-swa va))]
                            (recur (inc t) Snew (+ loss step-loss)
                                   (conj! cache step-map)))))))))
              {:cache (persistent! cache) :loss loss :n-pred (max 0 (dec T)) :final-state S}))]
    result))

(defn backward
  "Pure-Jolt gradients of the mean cross-entropy loss w.r.t. every parameter."
  [{:keys [vocab d-in d-k d-v conv-kernel d-ff swa-window d-swa
           branch-norm qk-activation gate-mode tied-gate-activation
           swa-sinks params]} fwd]
  (let [V (long vocab) di (long d-in) dk (long d-k) dv (long d-v)
        K (long conv-kernel)
        dff (long (or d-ff 0))
        W (long (or swa-window 0))
        dswa (long (or d-swa dv))
        ns (long (or swa-sinks 0))
        bnorm? (boolean branch-norm)
        tied? (= :tied (or gate-mode :independent))
        kmode (if (= :relu (or tied-gate-activation :sigmoid)) 1 2)
        qkmode (case (or qk-activation :none) :none 0 :relu 1 :sigmoid 2
                 (throw (ex-info "invalid qk-activation"
                                 {:qk-activation qk-activation})))
        cache (:cache fwd)
        T (count cache)
        inv-n (/ 1.0 (double (max 1 (long (:n-pred fwd)))))
        ^doubles E (:E params) ^doubles conv-k (:conv-k params)
        ^doubles Wq (:Wq params) ^doubles Wk (:Wk params) ^doubles Wv (:Wv params)
        ^doubles Wg (when-not tied? (:Wg params)) ^doubles Wz (:Wz params)
        ^doubles Wr (when-not tied? (:Wr params))
        ^doubles rms-g (:rms-g params) ^doubles Wo (:Wo params)
        ^doubles Wup (when (pos? dff) (:Wup params))
        ^doubles bup (when (pos? dff) (:bup params))
        ^doubles Wgate (when (pos? dff) (:Wgate params))
        ^doubles bgate (when (pos? dff) (:bgate params))
        ^doubles Wdown (when (pos? dff) (:Wdown params))
        ^doubles bdown (when (pos? dff) (:bdown params))
        ^doubles Wqa (when (pos? W) (:Wqa params))
        ^doubles Wka (when (pos? W) (:Wka params))
        ^doubles Wva (when (pos? W) (:Wva params))
        ^doubles b-lag (when (pos? W) (:b_lag params))
        ^doubles sink-k (when (and (pos? W) (pos? ns)) (:swa-sink-k params))
        ^doubles sink-v (when (and (pos? W) (pos? ns)) (:swa-sink-v params))
        grads (into {} (for [k (keys params)]
                         [k (zeros (alength ^doubles (get params k)))]))
        ^doubles dE (:E grads) ^doubles dConvK (:conv-k grads) ^doubles dConvB (:conv-b grads)
        ^doubles dWq (:Wq grads) ^doubles dWk (:Wk grads) ^doubles dWv (:Wv grads)
        ^doubles dWg (when-not tied? (:Wg grads))
        ^doubles dbg (when-not tied? (:bg grads))
        ^doubles dWz (:Wz grads) ^doubles dbz (:bz grads)
        ^doubles dWr (when-not tied? (:Wr grads))
        ^doubles dbr (when-not tied? (:br grads)) ^doubles drms (:rms-g grads)
        ^doubles dWo (:Wo grads) ^doubles dbo (:bo grads)
        ^doubles dWup (if (pos? dff) (:Wup grads) (double-array 0))
        ^doubles dbup (if (pos? dff) (:bup grads) (double-array 0))
        ^doubles dWgate (if (pos? dff) (:Wgate grads) (double-array 0))
        ^doubles dbgate (if (pos? dff) (:bgate grads) (double-array 0))
        ^doubles dWdown (if (pos? dff) (:Wdown grads) (double-array 0))
        ^doubles dbdown (if (pos? dff) (:bdown grads) (double-array 0))
        ^doubles dWqa (if (pos? W) (:Wqa grads) (double-array 0))
        ^doubles dWka (if (pos? W) (:Wka grads) (double-array 0))
        ^doubles dWva (if (pos? W) (:Wva grads) (double-array 0))
        ^doubles dblag (if (pos? W) (:b_lag grads) (double-array 0))
        ^doubles dSinkK (when (and (pos? W) (pos? ns)) (:swa-sink-k grads))
        ^doubles dSinkV (when (and (pos? W) (pos? ns)) (:swa-sink-v grads))
        ^doubles dnormgla (when bnorm? (:norm-gla-g grads))
        ^doubles dnormswa (when (and bnorm? (pos? W)) (:norm-swa-g grads))
        ^doubles norm-gla-g (when bnorm? (:norm-gla-g params))
        ^doubles norm-swa-g (when (and bnorm? (pos? W)) (:norm-swa-g params))
        zero-state (zeros (* dk dv))
        de-extra (when (pos? W)
                   (vec (for [_ (range T)] (double-array di))))]
    (loop [t (dec T) ^doubles dS-carry zero-state]
      (if (>= t 0)
        (let [step (nth cache t)
              token (long (:token step))
              target (long (:target step))
              ^doubles e (:e step) ^doubles q (:q step) ^doubles kk (:k step)
              ^doubles v (:v step) ^doubles g (:g step) ^doubles S (:S step)
              ^doubles o-pre (:o-pre step) ^doubles o-gated (:o-gated step)
              ^doubles o-norm (:o step) ^doubles probs (:probs step)
              ^double rms (double (:rms step)) ^doubles zg (:zg step)
              ^doubles sil (:sil step) ^doubles rgate (:rgate step)
              ^doubles Sprev (if (pos? t) ^doubles (:S (nth cache (dec t))) zero-state)
              dlogits (double-array V)
              _ (when (>= target 0)
                  (dotimes [c V] (aset dlogits c (* inv-n (aget probs c))))
                  (aset dlogits target (* inv-n (- (aget probs target) 1.0))))
              _ (dotimes [c V] (aset dbo c (+ (aget dbo c) (aget dlogits c))))
              ^doubles do (double-array dv)
              _ (dotimes [c V]
                  (let [dl (aget dlogits c)]
                    (when (not= dl 0.0)
                      (let [off (* (long c) dv)]
                        (dotimes [l dv]
                          (aset dWo (+ off l) (+ (aget dWo (+ off l)) (* dl (aget o-norm l)))))))))
              _ (dotimes [l dv]
                  (loop [c 0 acc 0.0]
                    (if (< c V)
                      (recur (inc c) (+ acc (* (aget dlogits c) (aget Wo (+ (* (long c) dv) l)))))
                      (aset do l acc))))
              ^doubles ffn-up (double-array (if (pos? dff) dff 1))
              ^doubles ffn-gate (double-array (if (pos? dff) dff 1))
              ^doubles ffn-h (double-array (if (pos? dff) dff 1))
              ^doubles o-norm-in (double-array dv)
              _ (if (pos? dff)
                  (do
                    (dotimes [hh dff]
                      (let [off (* (long hh) dv)]
                        (loop [l 0 aup (aget bup hh) ag (aget bgate hh)]
                          (if (< l dv)
                            (let [ol (aget o-gated l)]
                              (recur (inc l)
                                     (+ aup (* (aget Wup (+ off l)) ol))
                                     (+ ag (* (aget Wgate (+ off l)) ol))))
                            (let [sg (sigmoid ag)]
                              (aset ffn-up hh aup)
                              (aset ffn-gate hh ag)
                              (aset ffn-h hh (* ag sg aup)))))))
                    (dotimes [l dv]
                      (loop [hh 0 acc (aget bdown l)]
                        (if (< hh dff)
                          (recur (inc hh)
                                 (+ acc (* (aget Wdown (+ (* (long l) dff) hh))
                                           (aget ffn-h hh))))
                          (aset o-norm-in l (+ (aget o-gated l) acc))))))
                  (System/arraycopy o-gated 0 o-norm-in 0 dv))
              ;; RMSNorm backward
              _ (let [inv-r (/ 1.0 (double rms))
                      dot (loop [j 0 s 0.0]
                            (if (< j dv)
                              (recur (inc j)
                                     (+ s (* (aget do j) (aget rms-g j) (aget o-norm-in j))))
                              s))]
                  (dotimes [l dv]
                    (let [og (aget o-norm-in l)]
                      (aset drms l (+ (aget drms l) (* (aget do l) og inv-r)))
                      (aset do l (- (* (aget rms-g l) inv-r (aget do l))
                                    (/ (* og dot) (* (double dv) (double rms) (double rms) (double rms))))))))
              ;; FFN backward
              _ (when (pos? dff)
                  (let [dh (double-array dff)
                        dup (double-array dff)
                        dgate (double-array dff)]
                    (dotimes [l dv]
                      (let [dl (aget do l)]
                        (aset dbdown l (+ (aget dbdown l) dl))
                        (loop [hh 0]
                          (if (< hh dff)
                            (let [off (+ (* (long l) dff) hh)]
                              (aset dWdown off (+ (aget dWdown off) (* dl (aget ffn-h hh))))
                              (aset dh hh (+ (aget dh hh) (* (aget Wdown off) dl)))
                              (recur (inc hh)))
                            nil))))
                    (dotimes [hh dff]
                      (let [gv (aget ffn-gate hh)
                            sg (sigmoid gv)
                            silv (* gv sg)
                            dhh (aget dh hh)
                            du (* dhh silv)
                            dgv (* (* dhh (aget ffn-up hh))
                                   (* sg (+ 1.0 (* gv (- 1.0 sg)))))]
                        (aset dup hh du)
                        (aset dgate hh dgv)
                        (aset dbup hh (+ (aget dbup hh) du))
                        (aset dbgate hh (+ (aget dbgate hh) dgv))))
                    (dotimes [l dv]
                      (let [ol (aget o-gated l)]
                        (loop [hh 0 acc (aget do l)]
                          (if (< hh dff)
                            (let [off (+ (* (long hh) dv) l)
                                  du (aget dup hh)
                                  dg (aget dgate hh)]
                              (aset dWup off (+ (aget dWup off) (* du ol)))
                              (aset dWgate off (+ (aget dWgate off) (* dg ol)))
                              (recur (inc hh)
                                     (+ acc
                                        (* (aget Wup off) du)
                                        (* (aget Wgate off) dg))))
                            (aset do l acc)))))))
              ;; silu output gate backward
              ^doubles do-pre (double-array dv)
              ^doubles dgate-z (double-array dv)
              _ (dotimes [l dv]
                  (let [zl (aget zg l) sg (sigmoid zl)]
                    (aset do-pre l (* (aget do l) (aget sil l)))
                    (aset dgate-z l (* (aget do l) (aget o-pre l) sg (+ 1.0 (* zl (- 1.0 sg))))))
                  (aset dbz l (+ (aget dbz l) (aget dgate-z l))))
              ^doubles d-lin (double-array dv)
              ^doubles d-swa (double-array dv)
              _ (if bnorm?
                  (let [lin-raw (double-array dv)]
                    (dotimes [l dv]
                      (aset lin-raw l
                            (loop [j 0 acc 0.0]
                              (if (< j dk)
                                (recur (inc j)
                                       (+ acc (* (aget q j)
                                                 (aget S (+ (* (long j) dv) l)))))
                                acc))))
                    (let [sq (loop [l 0 s 0.0]
                               (if (< l dv)
                                 (let [vv (aget lin-raw l)]
                                   (recur (inc l) (+ s (* vv vv))))
                                 s))
                          r (Math/sqrt (+ 1e-5 (/ sq (double dv))))
                          dot (loop [l 0 s 0.0]
                                (if (< l dv)
                                  (recur (inc l)
                                         (+ s (* (aget do-pre l)
                                                 (aget norm-gla-g l)
                                                 (aget lin-raw l))))
                                  s))]
                      (dotimes [l dv]
                        (let [dy (aget do-pre l)
                              gain (aget norm-gla-g l)
                              x (aget lin-raw l)]
                          (aset dnormgla l (+ (aget dnormgla l)
                                              (* dy x (/ 1.0 r))))
                          (aset d-lin l
                                (- (* gain (/ 1.0 r) dy)
                                   (/ (* x dot) (* (double dv) r r r))))))))
                  (System/arraycopy do-pre 0 d-lin 0 dv))
              ;; SWA backward
              _ (when (pos? W)
                  (let [^doubles qa (:q-swa step)
                        nwin (if (>= (inc t) W) W (inc t))
                        ntot (+ nwin ns)
                        inv (/ 1.0 (Math/sqrt (double dswa)))
                        scores (double-array ntot)]
                    (dotimes [lag nwin]
                      (let [s-idx (- (long t) (long lag))
                            ^doubles k-s (:k-swa (nth cache s-idx))
                            dotv (loop [j 0 acc 0.0]
                                   (if (< j dswa)
                                     (recur (inc j) (+ acc (* (aget qa j) (aget k-s j))))
                                     acc))]
                        (aset scores lag (+ (* dotv inv) (aget b-lag lag)))))
                    (dotimes [s ns]
                      (let [off (* s dswa)]
                        (aset scores (+ nwin s)
                              (* inv (loop [j 0 acc 0.0]
                                       (if (< j dswa)
                                         (recur (inc j)
                                                (+ acc (* (aget qa j)
                                                          (aget sink-k (+ off j)))))
                                         acc))))))
                    (let [mx (loop [i 0 m (aget scores 0)]
                               (if (< i ntot)
                                 (let [vv (aget scores i)]
                                   (recur (inc i) (if (> vv m) vv m)))
                                 m))
                          total (loop [i 0 s 0.0]
                                  (if (< i ntot)
                                    (let [ev (Math/exp (- (aget scores i) mx))]
                                      (aset scores i ev)
                                      (recur (inc i) (+ s ev)))
                                    s))]
                      (dotimes [i ntot]
                        (aset scores i (/ (aget scores i) total)))
                      (if bnorm?
                        (let [swa-raw (double-array dv)]
                          (dotimes [l dv]
                            (let [win (loop [lag 0 s 0.0]
                                        (if (< lag nwin)
                                          (let [s-idx (- (long t) (long lag))
                                                ^doubles v-s (:v-swa (nth cache s-idx))]
                                            (recur (inc lag)
                                                   (+ s (* (aget scores lag) (aget v-s l)))))
                                          s))]
                              (aset swa-raw l
                                    (loop [si 0 acc win]
                                      (if (< si ns)
                                        (recur (inc si)
                                               (+ acc (* (aget scores (+ nwin si))
                                                         (aget sink-v (+ (* si dv) l)))))
                                        acc)))))
                          (let [sq (loop [l 0 s 0.0]
                                     (if (< l dv)
                                       (let [vv (aget swa-raw l)]
                                         (recur (inc l) (+ s (* vv vv))))
                                       s))
                                r (Math/sqrt (+ 1e-5 (/ sq (double dv))))
                                dot (loop [l 0 s 0.0]
                                      (if (< l dv)
                                        (recur (inc l)
                                               (+ s (* (aget do-pre l)
                                                       (aget norm-swa-g l)
                                                       (aget swa-raw l))))
                                        s))]
                            (dotimes [l dv]
                              (let [dy (aget do-pre l)
                                    gain (aget norm-swa-g l)
                                    x (aget swa-raw l)]
                                (aset dnormswa l (+ (aget dnormswa l)
                                                    (* dy x (/ 1.0 r))))
                                (aset d-swa l
                                      (- (* gain (/ 1.0 r) dy)
                                         (/ (* x dot) (* (double dv) r r r))))))))
                        (System/arraycopy do-pre 0 d-swa 0 dv)))
                    (let [dalpha (double-array ntot)
                          sum (loop [i 0 s 0.0]
                                (if (< i ntot)
                                  (let [da (if (< i nwin)
                                             (let [s-idx (- (long t) (long i))
                                                   ^doubles v-s (:v-swa (nth cache s-idx))]
                                               (loop [l 0 acc 0.0]
                                                 (if (< l dv)
                                                   (recur (inc l)
                                                          (+ acc (* (aget d-swa l) (aget v-s l))))
                                                   acc)))
                                             (let [off (* (- i nwin) dv)]
                                               (loop [l 0 acc 0.0]
                                                 (if (< l dv)
                                                   (recur (inc l)
                                                          (+ acc (* (aget d-swa l)
                                                                    (aget sink-v (+ off l)))))
                                                   acc))))]
                                    (aset dalpha i da)
                                    (recur (inc i) (+ s (* (aget scores i) da))))
                                  s))
                          dq-swa (double-array dswa)]
                      (dotimes [lag nwin]
                        (let [s-idx (- (long t) (long lag))
                              sstep (nth cache s-idx)
                              ^doubles es (:e sstep)
                              ^doubles ks (:k-swa sstep)
                              alpha (aget scores lag)
                              dscore (* alpha (- (aget dalpha lag) sum))
                              scale (* dscore inv)
                              ^doubles dextra-s (nth de-extra s-idx)]
                          (aset dblag lag (+ (aget dblag lag) dscore))
                          (dotimes [j dswa]
                            (aset dq-swa j (+ (aget dq-swa j) (* scale (aget ks j)))))
                          (dotimes [j dswa]
                            (let [dkj (* scale (aget qa j))
                                  off (* (long j) di)]
                              (dotimes [i di]
                                (let [esi (aget es i)]
                                  (aset dWka (+ off i) (+ (aget dWka (+ off i)) (* dkj esi)))
                                  (aset dextra-s i (+ (aget dextra-s i) (* (aget Wka (+ off i)) dkj)))))))
                          (dotimes [l dv]
                            (let [dvl (* alpha (aget d-swa l))
                                  off (* (long l) di)]
                              (dotimes [i di]
                                (let [esi (aget es i)]
                                  (aset dWva (+ off i) (+ (aget dWva (+ off i)) (* dvl esi)))
                                  (aset dextra-s i (+ (aget dextra-s i) (* (aget Wva (+ off i)) dvl)))))))))
                      (dotimes [s ns]
                        (let [alpha (aget scores (+ nwin s))
                              dscore (* alpha (- (aget dalpha (+ nwin s)) sum))
                              scale (* dscore inv)
                              off (* s dswa)]
                          (dotimes [l dv]
                            (let [gidx (+ (* s dv) l)]
                              (aset dSinkV gidx (+ (aget dSinkV gidx)
                                                   (* alpha (aget d-swa l))))))
                          (dotimes [j dswa]
                            (let [gidx (+ off j)
                                  sk (aget ^doubles sink-k gidx)]
                              (aset dSinkK gidx (+ (aget dSinkK gidx)
                                                   (* scale (aget qa j))))
                              (aset dq-swa j (+ (aget dq-swa j) (* scale sk)))))))
                      (let [^doubles dextra-t (nth de-extra t)]
                        (dotimes [j dswa]
                          (let [dqj (aget dq-swa j) off (* (long j) di)]
                            (dotimes [i di]
                              (aset dWqa (+ off i) (+ (aget dWqa (+ off i)) (* dqj (aget e i))))
                              (aset dextra-t i (+ (aget dextra-t i) (* (aget Wqa (+ off i)) dqj))))))))))
              ^doubles dq (double-array dk)
              ^doubles dS (double-array (* dk dv))
              _ (dotimes [j dk]
                  (let [qj (aget q j) off (* (long j) dv)]
                    (loop [l 0 acc 0.0]
                      (if (< l dv)
                        (let [sl (aget S (+ off l))]
                          (aset dS (+ off l) (+ (aget dS-carry (+ off l)) (* qj (aget d-lin l))))
                          (recur (inc l) (+ acc (* (aget d-lin l) sl))))
                        (aset dq j acc)))))
              ^doubles dg (double-array dk)
              ^doubles dk-vec (double-array dk)
              ^doubles dv-vec (double-array dv)
              ^doubles dr (double-array dv)
              _ (dotimes [j dk]
                  (let [off (* (long j) dv) gj (aget g j) kj (aget kk j)]
                    (loop [l 0 a-g 0.0 a-k 0.0]
                      (if (< l dv)
                        (let [ds (aget dS (+ off l))
                              rl (aget rgate l)
                              sp (aget Sprev (+ off l))]
                          (aset dv-vec l (+ (aget dv-vec l) (* ds kj)))
                          (if tied?
                            (recur (inc l) a-g (+ a-k (* ds (- (aget v l) sp))))
                            (do
                              (aset dr l (+ (aget dr l) (* ds gj sp)))
                              (recur (inc l)
                                     (+ a-g (* ds rl sp))
                                     (+ a-k (* ds (aget v l)))))))
                        (do (aset dg j a-g)
                            (aset dk-vec j a-k))))))
              ^doubles dS-prev (zeros (* dk dv))
              _ (dotimes [j dk]
                  (let [off (* (long j) dv) gj (aget g j) kj (aget kk j)]
                    (dotimes [l dv]
                      (aset dS-prev (+ off l)
                            (* (if tied? (- 1.0 kj) (* gj (aget rgate l)))
                               (aget dS (+ off l)))))))
              ^doubles dz (double-array dk)
              _ (when-not tied?
                  (dotimes [j dk]
                    (let [gj (aget g j)]
                      (aset dz j (* (aget dg j) gj (- 1.0 gj)))
                      (aset dbg j (+ (aget dbg j) (aget dz j))))))
              ^doubles dzr (double-array dv)
              _ (when-not tied?
                  (dotimes [l dv]
                    (let [rl (aget rgate l)]
                      (aset dzr l (* (aget dr l) rl (- 1.0 rl)))
                      (aset dbr l (+ (aget dbr l) (aget dzr l))))))
              ^doubles d-e (double-array di)]
          (dotimes [j dk]
            (let [off (* (long j) di)
                  dqj0 (aget dq j)
                  dkj0 (aget dk-vec j)
                  dqj (if (= qkmode 0) dqj0
                          (let [qv (aget q j)
                                dvq (if (= qkmode 1)
                                      (if (> qv 0.0) 1.0 0.0)
                                      (* qv (- 1.0 qv)))]
                            (* dqj0 dvq)))
                  km (if tied? kmode qkmode)
                  dkj (if (= km 0) dkj0
                          (let [kv (aget kk j)
                                dvk (if (= km 1)
                                      (if (> kv 0.0) 1.0 0.0)
                                      (* kv (- 1.0 kv)))]
                            (* dkj0 dvk)))
                  dzj (aget dz j)]
              (dotimes [i di]
                (let [ei (aget e i)
                      pre (+ (aget d-e i)
                             (* (aget Wq (+ off i)) dqj)
                             (* (aget Wk (+ off i)) dkj))]
                  (aset dWq (+ off i) (+ (aget dWq (+ off i)) (* dqj ei)))
                  (aset dWk (+ off i) (+ (aget dWk (+ off i)) (* dkj ei)))
                  (if tied?
                    (aset d-e i pre)
                    (do
                      (aset dWg (+ off i) (+ (aget dWg (+ off i)) (* dzj ei)))
                      (aset d-e i (+ pre (* (aget Wg (+ off i)) dzj)))))))))
          (dotimes [l dv]
            (let [off (* (long l) di) dvl (aget dv-vec l)
                  dzl (aget dgate-z l) dzrl (aget dzr l)]
              (dotimes [i di]
                (let [ei (aget e i)
                      pre (+ (aget d-e i)
                             (* (aget Wv (+ off i)) dvl)
                             (* (aget Wz (+ off i)) dzl))]
                  (aset dWv (+ off i) (+ (aget dWv (+ off i)) (* dvl ei)))
                  (aset dWz (+ off i) (+ (aget dWz (+ off i)) (* dzl ei)))
                  (if tied?
                    (aset d-e i pre)
                    (do
                      (aset dWr (+ off i) (+ (aget dWr (+ off i)) (* dzrl ei)))
                      (aset d-e i (+ pre (* (aget Wr (+ off i)) dzrl)))))))))
          (let [^doubles dextra (when (pos? W) (nth de-extra t))
                ^doubles emb (double-array di)
                _ (System/arraycopy ^doubles (:emb step) 0 emb 0 di)]
            (dotimes [i di]
              (let [dei (+ (aget d-e i) (if (pos? W) (aget dextra i) 0.0))]
                (aset dConvB i (+ (aget dConvB i) dei))
                (dotimes [l K]
                  (let [t2 (- (long t) (long l))]
                    (when (>= t2 0)
                      (let [past (nth cache t2)
                            past-token (long (:token past))
                            ^doubles past-emb (:emb past)
                            pv (aget past-emb i)]
                        (aset dConvK (+ (* (long i) K) l)
                              (+ (aget dConvK (+ (* (long i) K) l))
                                 (* dei pv)))
                        (aset dE (+ (* past-token di) i)
                              (+ (aget dE (+ (* past-token di) i))
                                 (* dei (aget conv-k (+ (* (long i) K) l))))))))))))
          (recur (dec t) dS-prev))
        grads))))

(defn- adam-step!
  [{:keys [params opt branch-norm] :as model} grads
   {:keys [lr beta1 beta2 eps weight-decay]
    :or {lr 0.05 beta1 0.9 beta2 0.999 eps 1e-8 weight-decay 0.0}}]
  (let [t (inc (long (:step model)))
        b1 (double beta1) b2 (double beta2)
        b1t (- 1.0 (Math/pow b1 t))
        b2t (- 1.0 (Math/pow b2 t))
        lr (double lr) wd (double weight-decay) eps (double eps)
        decay-keys #{:E :conv-k :Wq :Wk :Wv :Wg :Wz :Wr :Wo :Wup :Wgate :Wdown
                     :Wqa :Wka :Wva :swa-sink-k :swa-sink-v}]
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

(defn train-step!
  "One pure-Jolt full-batch gradient step on `tokens` (forward, backward,
  pure Adam). Same return shape as holon.memory.gla/train-step!."
  ([model tokens] (train-step! model tokens {}))
  ([model tokens opts]
   (let [fwd (forward model tokens)
         grads (backward model fwd)
         model (adam-step! model grads opts)
         preds (filter (fn [st] (>= (long (:target st)) 0)) (:cache fwd))
         n (count preds)
         correct (count (filter (fn [st] (= (argmax ^doubles (:probs st)) (long (:target st)))) preds))
         loss (if (pos? n) (/ (double (:loss fwd)) (double n)) 0.0)
         accuracy (if (pos? n) (/ (double correct) (double n)) 0.0)]
     {:model model :loss loss :accuracy accuracy})))
