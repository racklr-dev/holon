(require '[holon.memory.gla :as cg])
(set! *warn-on-reflection* true)
(def pfile (nth *command-line-args* 1))
(def rfile (nth *command-line-args* 0))
(def seed (Long/parseLong (nth *command-line-args* 2)))
(def nwin (Integer/parseInt (nth *command-line-args* 3)))
(def T 32) (def V 256) (def di 128) (def dk 128) (def dv 128) (def K 3) (def dff 1024) (def W 64) (def dswa 16)
(def ptot 609727) (def L 4)
(def corpus "/tmp/bifrost-plain.txt")
(defn load-flat [f n] (let [^doubles a (double-array n)] (with-open [in (java.io.DataInputStream. (java.io.FileInputStream. f))] (dotimes [i n] (aset a i (.readDouble in)))) a))
(def n (* L ptot))
(let [^doubles P (load-flat pfile n)
      ch (cg/window-reader corpus T nwin seed)
      ^doubles Gsum (double-array n)]
  (loop []
    (let [w (cg/next-window ch)]
      (when w
        (let [toks (long-array T) tg (long-array T)]
          (dotimes [t T] (aset toks t (long (aget ^bytes w t))))
          (dotimes [t (dec T)] (aset tg t (aget toks (inc t))))
          (aset tg (dec T) -1)
          (dotimes [l L]
            (let [bl (#'cg/buf-layout V di dk dv T W dswa)
                  B (double-array (second bl))
                  ctx (long-array 26) rctx (double-array (+ 2 dv W 4))
                  Psl (double-array n)]
              (System/arraycopy P (* l ptot) Psl 0 n)
              (#'cg/forward-region V di dk dv K dff T W dswa 0 0 toks tg Psl B ctx rctx (double-array 0) (if (= l 0) 0 1))
              (#'cg/softmax-loss B (:logits (first bl)) (dec T) (aget toks (dec T)) Gsum l)))
        (recur))))
  (let [^java.io.DataOutputStream out (java.io.DataOutputStream. (java.io.FileOutputStream. rfile))]
    (dotimes [k n] (.writeDouble out (aget Gsum k)))
    (.close out)))
)