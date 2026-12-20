(ns holon.memory.gla.tied
  "Pure-Jolt streaming and evaluation helpers for the opt-in tied
  write/forget gate GLA mode (g_t = 1 - k_t, no Wg/bg/Wr/br).")

(defn- zeros ^doubles [^long n] (double-array n))

(defn- sigmoid ^double [^double x]
  (let [e (Math/exp (- x))]
    (/ 1.0 (+ 1.0 e))))

(defn- activate ^double [^double x mode]
  (cond
    (= mode :none) x
    (= mode :relu) (if (< x 0.0) 0.0 x)
    :else (sigmoid x)))

(defn- dot-row ^double [^doubles W ^long off ^doubles e ^long n]
  (loop [i 0 acc 0.0]
    (if (< i n)
      (recur (inc i) (+ acc (* (aget W (+ off i)) (aget e i))))
      acc)))

(defn- matvec-out ^doubles [^doubles W ^doubles e ^long outdim ^long di]
  (let [out (zeros outdim)]
    (dotimes [j outdim]
      (aset out j (dot-row W (* j di) e di)))
    out))

(defn- proj-vec ^doubles [ctx pkey outdim]
  (when-let [^doubles W (get (:params ctx) pkey)]
    (matvec-out W (:e ctx) outdim (:di ctx))))

(defn- conv-term ^double [ctx i l]
  (let [{:keys [hist params di K]} ctx
        idx (- (count hist) 1 (long l))]
    (if (< idx 0)
      0.0
      (* (aget ^doubles (:conv-k params) (+ (* (long i) K) l))
         (aget ^doubles (:E params)
               (+ (* (long (nth hist idx)) di) i))))))

(defn- conv-val ^double [ctx i]
  (+ (aget ^doubles (:conv-b (:params ctx)) i)
     (reduce + 0.0 (map #(conv-term ctx i %) (range (:K ctx))))))

(defn- conv-vec ^doubles [ctx]
  (let [e (zeros (:di ctx))]
    (dotimes [i (:di ctx)] (aset e i (conv-val ctx i)))
    e))

(defn- sl-values [ctx]
  (let [dv (:dv ctx)
        zg (matvec-out ^doubles (get (:params ctx) :Wz) (:e ctx) dv (:di ctx))
        bz ^doubles (:bz (:params ctx))
        sil (zeros dv)]
    (dotimes [l dv]
      (let [zl (+ (aget zg l) (aget bz l))]
        (aset zg l zl)
        (aset sil l (* zl (sigmoid zl)))))
    {:zg zg :sil sil}))

(defn- qkv-values [ctx]
  (let [dk (:dk ctx) dv (:dv ctx)
        q (proj-vec ctx :Wq dk)
        k (proj-vec ctx :Wk dk)
        v (proj-vec ctx :Wv dv)]
    (dotimes [j dk]
      (aset q j (activate (aget q j) (:qk-mode ctx)))
      (aset k j (activate (aget k j) (:kmode ctx))))
    {:q q :k k :v v}))

(defn- softmax-inplace [^doubles z ^long n]
  (let [mx (loop [i 0 m (aget z 0)]
             (if (< i n)
               (recur (inc i) (if (> (aget z i) m) (aget z i) m))
               m))
        total (loop [i 0 s 0.0]
                (if (< i n)
                  (let [ev (Math/exp (- (aget z i) mx))]
                    (aset z i ev)
                    (recur (inc i) (+ s ev)))
                  s))]
    (dotimes [i n] (aset z i (/ (aget z i) total)))))

(defn- swa-scores [ctx qa ks]
  (let [W (:W ctx) n (:swa-n ctx) dswa (:dswa ctx)
        ns (long (:ns ctx))
        nwin (if (>= (inc n) W) W (inc n))
        ntot (+ nwin ns)
        inv (/ 1.0 (Math/sqrt (double dswa)))
        b-lag ^doubles (:b_lag (:params ctx))
        ^doubles sink-k (:sink-k ctx)
        out (zeros ntot)]
    (dotimes [lag nwin]
      (let [row ^doubles (nth ks (mod (- (long n) lag) W))]
        (aset out lag (+ (* (dot-row qa 0 row dswa) inv) (aget b-lag lag)))))
    (dotimes [s ns]
      (aset out (+ nwin s)
            (* (dot-row sink-k (* s dswa) qa dswa) inv)))
    (softmax-inplace out ntot)
    out))

(defn- swa-value [ctx scores l]
  (let [W (:W ctx) n (:swa-n ctx) vs (:vs ctx) dv (:dv ctx)
        ns (long (:ns ctx))
        nwin (if (>= (inc n) W) W (inc n))
        ntot (+ nwin ns)
        ^doubles sink-v (:sink-v ctx)]
    (loop [i 0 acc 0.0]
      (if (< i ntot)
        (if (< i nwin)
          (let [row ^doubles (nth vs (mod (- (long n) i) W))]
            (recur (inc i) (+ acc (* (aget ^doubles scores i) (aget row l)))))
          (let [si (- i nwin)]
            (recur (inc i)
                   (+ acc (* (aget ^doubles scores i)
                             (aget sink-v (+ (* si dv) l)))))))
        acc))))

(defn- swa-values [ctx scores]
  (let [dv (:dv ctx) out (zeros dv)]
    (dotimes [l dv] (aset out l (swa-value ctx scores l)))
    out))

(defn- swa-step [ctx]
  (if (zero? (long (:W ctx)))
    {:out nil :ks nil :vs nil :n 0}
    (let [W (:W ctx) n (:swa-n ctx) dswa (:dswa ctx) slot (mod n W)
          qa (proj-vec ctx :Wqa dswa)
          ka (proj-vec ctx :Wka dswa)
          va (proj-vec ctx :Wva (:dv ctx))
          ks (assoc (vec (:ks ctx)) slot ka)
          vs (assoc (vec (:vs ctx)) slot va)
          ctx2 (assoc ctx :ks ks :vs vs)
          scores (swa-scores ctx2 qa ks)]
      {:out (swa-values ctx2 scores) :ks ks :vs vs :n (inc n)})))

(defn- recur-next ^doubles [ctx k v]
  (let [dk (:dk ctx) dv (:dv ctx)
        old ^doubles (:S ctx)
        out (zeros (* dk dv))]
    (dotimes [j dk]
      (let [kj (aget k j) gj (- 1.0 kj) off (* j dv)]
        (dotimes [l dv]
          (aset out (+ off l)
                (+ (* gj (aget old (+ off l))) (* kj (aget v l)))))))
    out))

(defn- lin-at ^double [ctx l]
  (let [q ^doubles (:q ctx) S ^doubles (:Snew ctx)
        dk (:dk ctx) dv (:dv ctx)]
    (loop [j 0 acc 0.0]
      (if (< j dk)
        (recur (inc j) (+ acc (* (aget q j) (aget S (+ (* j dv) l)))))
        acc))))

(defn- swa-rms ^double [arr dv]
  (let [sq (reduce + 0.0 (for [i (range dv)]
                           (let [x (aget ^doubles arr i)] (* x x))))]
    (Math/sqrt (+ 1e-5 (/ sq (double dv))))))

(defn- branch-mix [ctx swa-out]
  (let [dv (:dv ctx)
        get-norm (fn [k] (get (:params ctx) k))
        rlin (if (:bnorm? ctx) (swa-rms (:lin ctx) dv) 1.0)
        rswa (if (and (:bnorm? ctx) (pos? (long (:W ctx))))
               (swa-rms swa-out dv) 1.0)
        ngg ^doubles (get-norm :norm-gla-g)
        nsg ^doubles (get-norm :norm-swa-g)
        o-pre (zeros dv) o (zeros dv)]
    (dotimes [l dv]
      (let [lv (aget ^doubles (:lin ctx) l)
            sv (if swa-out (aget ^doubles swa-out l) 0.0)
            val (if (:bnorm? ctx)
                  (+ (* lv (/ 1.0 rlin) (aget ngg l))
                     (if (pos? (long (:W ctx)))
                       (* sv (/ 1.0 rswa) (aget nsg l)) 0.0))
                  (if (pos? (long (:W ctx))) (+ lv sv) lv))]
        (aset o-pre l val)
        (aset o l (* val (aget ^doubles (:sil ctx) l)))))
    {:o-pre o-pre :o o}))

(defn- ffn-h-val ^double [ctx h]
  (let [dv (:dv ctx) params (:params ctx) o ^doubles (:o ctx)
        Wup ^doubles (:Wup params) Wgate ^doubles (:Wgate params)
        bup ^doubles (:bup params) bgate ^doubles (:bgate params)
        off (* h dv)]
    (loop [l 0 aup (aget bup h) ag (aget bgate h)]
      (if (< l dv)
        (let [ol (aget o l)]
          (recur (inc l)
                 (+ aup (* (aget Wup (+ off l)) ol))
                 (+ ag (* (aget Wgate (+ off l)) ol))))
        (* ag (sigmoid ag) aup)))))

(defn- ffn-out ^doubles [ctx]
  (let [dv (:dv ctx) dff (:dff ctx) o ^doubles (:o ctx)]
    (if (pos? dff)
      (let [params (:params ctx)
            h (zeros dff)
            Wdown ^doubles (:Wdown params)
            bdown ^doubles (:bdown params)
            out (zeros dv)]
        (dotimes [hh dff] (aset h hh (ffn-h-val ctx hh)))
        (dotimes [l dv]
          (aset out l (+ (aget o l) (aget bdown l)
                         (dot-row Wdown (* (long l) dff) h dff))))
        out)
      (let [a (double-array dv)] (System/arraycopy o 0 a 0 dv) a))))

(defn- readout-probs [ctx ffn-o]
  (let [dv (:dv ctx) V (:V ctx) rms-g ^doubles (:rms-g (:params ctx))
        rms (swa-rms ffn-o dv)
        onorm (zeros dv)]
    (dotimes [l dv] (aset onorm l (* (aget rms-g l) (/ (aget ffn-o l) rms))))
    (let [Wo ^doubles (:Wo (:params ctx)) bo ^doubles (:bo (:params ctx))
          logits (zeros V)]
      (dotimes [c V]
        (aset logits c (+ (aget bo c) (dot-row Wo (* c dv) onorm dv))))
      (let [probs (double-array logits)]
        (softmax-inplace probs V)
        {:rms rms :o onorm :logits logits :probs probs}))))

(defn- lin-vec ^doubles [ctx]
  (let [arr (zeros (:dv ctx))]
    (dotimes [l (:dv ctx)] (aset arr l (lin-at ctx l)))
    arr))

(defn- token-forward [ctx]
  (let [e (conv-vec ctx)
        ctx (assoc ctx :e e)
        {:keys [q k v]} (qkv-values ctx)
        {sil :sil zg :zg} (sl-values ctx)
        swa (swa-step ctx)
        ctx2 (assoc ctx :q q :k k :v v :sil sil :zg zg
                    :swa-out (:out swa) :swa-n (:n swa))
        Snew (recur-next ctx2 k v)
        ctx3 (assoc ctx2 :Snew Snew)
        mixed (branch-mix (assoc ctx3 :lin (lin-vec ctx3)) (:out swa))
        o-gated (:o mixed)
        ctx4 (assoc ctx3 :o o-gated)
        ffn-o (ffn-out ctx4)
        ro (readout-probs ctx4 ffn-o)]
    {:S Snew :ks (:ks swa) :vs (:vs swa) :swa-n (:n swa)
     :e e :q q :k k :v v :zg zg :sil sil :S-step Snew
     :o-pre (:o-pre mixed) :o-gated o-gated :o (:o ro)
     :rms (:rms ro) :logits (:logits ro) :probs (:probs ro)}))

(defn- ring-rows [rows W stride]
  (if (and (vector? rows) (= (count rows) W))
    rows
    (vec (repeat W (zeros stride)))))

(defn- model-dims [model]
  (let [dv (long (:d-v model))]
    {:V (long (:vocab model)) :di (long (:d-in model))
     :dk (long (:d-k model)) :dv dv :K (long (:conv-kernel model))
     :dff (long (or (:d-ff model) 0))
     :W (long (or (:swa-window model) 0))
     :dswa (long (or (:d-swa model) dv))}))

(defn- sink-fields [model state ^long W]
  (let [ns (long (or (:swa-sinks model) 0))
        params (:params model)
        use? (and (pos? W) (pos? ns))]
    (cond-> {:ns ns}
      use? (assoc :sink-k (or (:swa-sink-k state) (:swa-sink-k params))
                  :sink-v (or (:swa-sink-v state) (:swa-sink-v params))))))

(defn- stream-ctx [model state tok]
  (let [{:keys [V di dk dv K dff W dswa]} (model-dims model)
        recent (vec (or (:recent state) []))
        n (long (or (:swa-n state) 0))]
    (merge
     {:V V :di di :dk dk :dv dv :K K :dff dff :W W :dswa dswa
      :params (:params model) :hist (conj recent tok)
      :S (or (:S state) (zeros (* dk dv)))
      :ks (when (pos? W) (ring-rows (:swa-k state) W dswa))
      :vs (when (pos? W) (ring-rows (:swa-v state) W dv))
      :swa-n n
      :qk-mode (or (:qk-activation model) :none)
      :kmode (or (:tied-gate-activation model) :sigmoid)
      :bnorm? (boolean (:branch-norm model))
      :tok tok :recent recent}
     (sink-fields model state W))))

(defn- next-recent [recent K tok]
  (if (> K 1)
    (vec (take-last (dec K) (concat recent [tok])))
    []))

(defn stream-advance [model state tok]
  (let [ctx (stream-ctx model state tok)
        out (token-forward ctx)
        W (:W ctx)
        ns (long (:ns ctx))
        state' (cond-> {:S (:S out)
                        :recent (next-recent (:recent ctx) (:K ctx) tok)
                        :probs (:probs out)}
                 (pos? W) (assoc :swa-k (:ks out) :swa-v (:vs out)
                                 :swa-n (:swa-n out))
                 (and (pos? W) (pos? ns))
                 (assoc :swa-sinks ns
                        :swa-sink-k (:sink-k ctx)
                        :swa-sink-v (:sink-v ctx)))]
    (with-meta state' (meta state))))

(defn- pure-forward [model tokens]
  ((requiring-resolve (symbol "holon.memory.gla.pure" "forward")) model tokens))

(defn- argmax-probs ^long [^doubles p]
  (let [n (alength p)]
    (reduce (fn [best i]
              (if (> (aget p i) (aget p best)) i best))
            0 (range 1 n))))

(defn- cache-metrics [fwd]
  (let [preds (filter #(>= (long (:target %)) 0) (:cache fwd))
        n (count preds)
        correct (count (filter #(= (argmax-probs ^doubles (:probs %))
                                   (long (:target %)))
                               preds))]
    {:n n
     :loss (if (pos? n) (/ (double (:loss fwd)) (double n)) 0.0)
     :correct correct
     :accuracy (if (pos? n) (/ (double correct) (double n)) 0.0)}))

(defn evaluate [model sequences]
  (let [res (mapv (fn [seq] (cache-metrics (pure-forward model seq))) sequences)
        total-n (reduce + (map :n res))
        total-loss (reduce + (map (fn [r] (* (:loss r) (:n r))) res))
        total-correct (reduce + (map :correct res))]
    {:loss (if (pos? total-n) (/ (double total-loss) (double total-n)) 0.0)
     :accuracy (if (pos? total-n) (/ (double total-correct) (double total-n)) 0.0)}))

(defn next-probs [model prefix]
  (let [V (long (:vocab model)) toks (vec prefix)]
    (if (empty? toks)
      (let [p (double-array V) u (/ 1.0 (double V))]
        (dotimes [i V] (aset p i u))
        p)
      (let [probs ^doubles (:probs (peek (:cache (pure-forward model toks))))]
        (double-array probs)))))

(defn score-stream [model tokens]
  (let [m (cache-metrics (pure-forward model tokens))]
    (assoc m :bpb (/ (:loss m) (Math/log 2.0)))))
