(require '[holon.memory.gla :as gla])
(set! *warn-on-reflection* true)
(def pfile (nth *command-line-args* 0))
(def ntok (Integer/parseInt (nth *command-line-args* 1)))
(defn zeros [^long n] (double-array n))
(def V 256) (def di 128) (def dk 128) (def dv 128) (def K 3) (def dff 1024) (def W 64) (def dswa 16)
(def ptot 609727)
(def L (long (/ (.length (java.io.File. pfile)) (* 8 ptot))))
(def P (let [^doubles a (double-array (* L ptot))]
         (with-open [in (java.io.DataInputStream. (java.io.FileInputStream. pfile))]
           (dotimes [i (* L ptot)] (aset a i (.readDouble in))))
         a))
(def T 2048)
(def bl (#'gla/buf-layout V di dk dv T W dswa))
(def rng (java.util.Random. 42))
(def toks (long-array T))
(dotimes [t T] (aset toks t 0))
(when (> (count *command-line-args*) 2)
  (let [^String pr (nth *command-line-args* 2)
        n (min T (.length pr))]
    (dotimes [i n] (aset toks (- T n i) (long (.charAt pr i))))))
(def out (StringBuilder.))
(dotimes [step ntok]
  (let [^longs tg (long-array T)
        _ (dotimes [t (dec T)] (aset tg t (aget toks (inc t))))
        _ (aset tg (dec T) -1)
        hin (atom (double-array 0))]
    (dotimes [l L]
      (let [off (* l ptot)
            B (zeros (second bl))
            boffs (first bl)
            ctx (long-array 26) rctx (double-array (+ 2 dv W 4))
            Psl (double-array ptot)]
        (System/arraycopy P off Psl 0 ptot)
        (#'gla/forward-region V di dk dv K dff T W dswa 0 0 toks tg Psl B ctx rctx @hin (if (= l 0) 0 1))
        (reset! hin (let [^doubles a (double-array (* T dv))]
                      (System/arraycopy B (aget ctx 11) a 0 (* T dv))
                      a))
        (when (= l (dec L))
          (let [lo (long (:logits boffs))
                t (dec T)
                mx (loop [c 0 m (- Double/MAX_VALUE)]
                    (if (< c V) (recur (inc c) (Math/max m (aget B (+ lo (* t V) c)))) m))
                ws (double-array V)
                _ (dotimes [c V] (aset ws c (Math/exp (- (aget B (+ lo (* t V) c)) mx))))
                sum (loop [c 0 s 0.0] (if (< c V) (recur (inc c) (+ s (aget ws c))) s))
                r (* (.nextDouble rng) sum)
                row (loop [c 0 acc 0.0]
                      (if (< c V)
                        (let [acc2 (+ acc (aget ws c))] (if (< r acc2) c (recur (inc c) acc2)))
                        (dec V)))]
            (.append out (char row))
            (aset toks (mod (inc step) T) (long row))))))
    (System/arraycopy toks 1 toks 0 (dec T))))
(println "gen:" (.toString out))
