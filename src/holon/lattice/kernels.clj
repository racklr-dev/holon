(ns holon.lattice.kernels
  "Native regions for the lattice model's hot per-node loops, with pure
  Clojure reference implementations used by equality tests. All kernels
  mutate only the arrays passed in and keep the same operation order as the
  reference loops so results stay bit-exact."
  (:require [jolt.native :refer [native defnative]]))

(set! *unchecked-math* true)

;; --- own rate (predict-all!) ---------------------------------------------------------------

(defn own-rate-pure!
  [^doubles out ^doubles mu ^doubles alpha ^doubles hflat ^longs src
   ^long k ^long C ^long sc]
  (dotimes [c C]
    (let [base (* (long c) k sc)]
      (loop [j 0 acc (aget mu c)]
        (if (< j k)
          (let [soff (* (long (aget src j)) sc)
                off (+ base (* (long j) sc))]
            (recur (inc j)
                   (loop [q 0 acc acc]
                     (if (< q sc)
                       (recur (inc q) (+ acc (* (aget alpha (+ off q))
                                                (aget hflat (+ soff q)))))
                       acc))))
          (aset out c (if (> acc 0.0) acc 0.0))))))
  nil)

(defn own-rate!
  [^doubles out ^doubles mu ^doubles alpha ^doubles hflat ^longs src
   ^long k ^long C ^long sc]
  (native [^doubles out ^doubles mu ^doubles alpha ^doubles hflat ^longs src
           ^long k ^long C ^long sc]
    (let [ksc (* k sc)]
      (dotimes [c C]
        (let [base (* c ksc)
              acc0 (aget mu c)
              acc (loop [j 0 acc acc0]
                    (if (< j k)
                      (let [soff (* (aget src j) sc)
                            off (+ base (* j sc))]
                        (recur (inc j)
                               (loop [q 0 acc acc]
                                 (if (< q sc)
                                   (recur (inc q)
                                          (+ acc (* (aget alpha (+ off q))
                                                    (aget hflat (+ soff q)))))
                                   acc))))
                      acc))]
          (aset out c (if (> acc 0.0) acc 0.0)))))
    nil))

;; --- blend node (adaptation only; no children reads own) ------------------------------------

(defn blend-pure!
  [^doubles lam ^doubles lam-ch ^doubles chsum ^doubles own ^doubles kappa
   ^doubles lo ^doubles lc ^doubles ybar ^doubles lamflat ^longs ch
   ^long nch ^long idx ^long C ^double max-growth]
  (if (zero? nch)
    (dotimes [c C]
      (aset chsum c 0.0)
      (let [cap (* max-growth (+ 1.0 (aget ybar c)))
            v (aget own c)
            v (if (> v cap) cap v)]
        (aset lam c (if (< v 0.0) 0.0 v))
        (aset lamflat (+ (* idx C) c) (aget lam c))))
    (dotimes [c C]
      (let [cs (loop [j 0 acc 0.0]
                 (if (< j nch)
                   (recur (inc j) (+ acc (aget lamflat (+ (* (long (aget ch j)) C) c))))
                   acc))
            l1 (aget lo c)
            l2 (aget lc c)
            widx (/ l2 (+ l1 l2 1e-12))
            b (* (aget kappa c) cs)
            v (+ (* widx (aget own c)) (* (- 1.0 widx) b))
            cap (* max-growth (+ 1.0 (aget ybar c)))]
        (aset chsum c cs)
        (aset lam-ch c b)
        (aset lam c (if (< v 0.0) 0.0 (if (> v cap) cap v)))
        (aset lamflat (+ (* idx C) c) (aget lam c)))))
  nil)

(defn blend!
  [^doubles lam ^doubles lam-ch ^doubles chsum ^doubles own ^doubles kappa
   ^doubles lo ^doubles lc ^doubles ybar ^doubles lamflat ^longs ch
   ^long nch ^long idx ^long C ^double max-growth]
  (native [^doubles lam ^doubles lam-ch ^doubles chsum ^doubles own
           ^doubles kappa ^doubles lo ^doubles lc ^doubles ybar ^doubles lamflat
           ^longs ch ^long nch ^long idx ^long C ^double max-growth]
    (if (= nch 0)
      (dotimes [c C]
        (aset chsum c 0.0)
        (let [cap (* max-growth (+ 1.0 (aget ybar c)))
              v (aget own c)
              v (if (> v cap) cap v)
              val (if (< v 0.0) 0.0 v)]
          (aset lam c val)
          (aset lamflat (+ (* idx C) c) val)))
      (dotimes [c C]
        (let [cs (loop [j 0 acc 0.0]
                   (if (< j nch)
                     (recur (inc j)
                            (+ acc (aget lamflat (+ (* (aget ch j) C) c))))
                     acc))
              l1 (aget lo c)
              l2 (aget lc c)
              widx (/ l2 (+ l1 l2 1e-12))
              b (* (aget kappa c) cs)
              v (+ (* widx (aget own c)) (* (- 1.0 widx) b))
              cap (* max-growth (+ 1.0 (aget ybar c)))
              val (if (< v 0.0) 0.0 (if (> v cap) cap v))]
          (aset chsum c cs)
          (aset lam-ch c b)
          (aset lam c val)
          (aset lamflat (+ (* idx C) c) val))))
    nil))

;; --- projected issued rate (fill-issued!) --------------------------------------------------

(defn fill-issued-pure!
  [^doubles out ^doubles mu ^doubles alpha ^doubles ybar ^doubles kappa
   ^doubles lo ^doubles lc ^doubles hflat ^doubles ybarflat ^doubles calibflat
   ^longs src ^longs ch ^long nch ^long idx ^long k ^long C ^long sc
   ^double max-growth ^double max-branching]
  (let [ksc (* k sc)]
    (dotimes [c C]
      (let [total (loop [j 0 acc 0.0]
                    (if (< j k)
                      (let [syoff (* (long (aget src j)) C)
                            off (+ (* (long c) ksc) (* (long j) sc))]
                        (recur (inc j)
                               (loop [q 0 acc acc]
                                 (if (< q sc)
                                   (recur (inc q)
                                          (+ acc (* (aget alpha (+ off q))
                                                    (aget ybarflat (+ syoff (mod q C))))))
                                   acc))))
                      acc))
            ybc (aget ybar c)
            share (/ total (if (> ybc 1e-9) ybc 1e-9))
            over? (> share max-branching)
            f (if over? (/ max-branching share) 1.0)
            mu-c (if over?
                   (+ (aget mu c) (* (- share max-branching) ybc))
                   (aget mu c))
            own0 (loop [j 0 acc mu-c]
                   (if (< j k)
                     (let [soff (* (long (aget src j)) sc)
                           off (+ (* (long c) ksc) (* (long j) sc))
                           ff (* f (aget alpha off))]
                       (recur (inc j)
                              (loop [q 0 acc acc]
                                (if (< q sc)
                                  (let [i (+ off q)]
                                    (recur (inc q)
                                           (+ acc (* (* f (aget alpha i))
                                                     (aget hflat (+ soff q))))))
                                  acc))))
                     acc))
            growth-cap (* max-growth (+ 1.0 ybc))
            own (let [v (if (< own0 0.0) 0.0 own0)]
                  (if (> v growth-cap) growth-cap v))
            res (if (zero? nch)
                  own
                  (let [cs (loop [j 0 acc 0.0]
                             (if (< j nch)
                               (recur (inc j)
                                      (+ acc (aget calibflat (+ (* (aget ch j) C) c))))
                               acc))
                        l1 (aget lo c)
                        l2 (aget lc c)
                        widx (/ l2 (+ l1 l2 1e-12))
                        b (* (aget kappa c) cs)
                        v (+ (* widx own) (* (- 1.0 widx) b))]
                    (if (< v 0.0) 0.0 (if (> v growth-cap) growth-cap v))))]
        (aset out c res)
        (aset calibflat (+ (* idx C) c) res))))
  nil)

(defn fill-issued!
  [^doubles out ^doubles mu ^doubles alpha ^doubles ybar ^doubles kappa
   ^doubles lo ^doubles lc ^doubles hflat ^doubles ybarflat ^doubles calibflat
   ^longs src ^longs ch ^long nch ^long idx ^long k ^long C ^long sc
   ^double max-growth ^double max-branching]
  (native [^doubles out ^doubles mu ^doubles alpha ^doubles ybar ^doubles kappa
           ^doubles lo ^doubles lc ^doubles hflat ^doubles ybarflat ^doubles calibflat
           ^longs src ^longs ch ^long nch ^long idx ^long k ^long C ^long sc
           ^double max-growth ^double max-branching]
    (let [ksc (* k sc)]
      (dotimes [c C]
        (let [total (loop [j 0 acc 0.0]
                      (if (< j k)
                        (let [syoff (* (aget src j) C)
                              off (+ (* c ksc) (* j sc))]
                          (recur (inc j)
                                 (loop [q 0 acc acc]
                                   (if (< q sc)
                                     (let [q2 (rem q C)]
                                       (recur (inc q)
                                              (+ acc (* (aget alpha (+ off q))
                                                        (aget ybarflat (+ syoff q2))))))
                                     acc))))
                        acc))
              ybc (aget ybar c)
              share (/ total (if (> ybc 1e-9) ybc 1e-9))
              over? (> share max-branching)
              f (if over? (/ max-branching share) 1.0)
              mu-c (if over?
                     (+ (aget mu c) (* (- share max-branching) ybc))
                     (aget mu c))
              own0 (loop [j 0 acc mu-c]
                     (if (< j k)
                       (let [soff (* (aget src j) sc)
                             off (+ (* c ksc) (* j sc))]
                         (recur (inc j)
                                (loop [q 0 acc acc]
                                  (if (< q sc)
                                    (recur (inc q)
                                           (+ acc (* (* f (aget alpha (+ off q)))
                                                     (aget hflat (+ soff q)))))
                                    acc))))
                       acc))
              growth-cap (* max-growth (+ 1.0 ybc))
              own (let [v (if (< own0 0.0) 0.0 own0)]
                    (if (> v growth-cap) growth-cap v))
              res (if (= nch 0)
                    own
                    (let [cs (loop [j 0 acc 0.0]
                               (if (< j nch)
                                 (recur (inc j)
                                        (+ acc (aget calibflat (+ (* (aget ch j) C) c))))
                                 acc))
                          l1 (aget lo c)
                          l2 (aget lc c)
                          widx (/ l2 (+ l1 l2 1e-12))
                          b (* (aget kappa c) cs)
                          v (+ (* widx own) (* (- 1.0 widx) b))]
                      (if (< v 0.0) 0.0 (if (> v growth-cap) growth-cap v))))]
          (aset out c res)
          (aset calibflat (+ (* idx C) c) res))))
    nil))

;; --- refresh node --------------------------------------------------------------------------

(defn refresh-pure!
  [^doubles mu ^doubles alpha ^doubles smu ^doubles tmu ^doubles h ^doubles mu-share
   ^doubles sa ^doubles ta ^doubles prior ^doubles ybar ^doubles ybarflat
   ^longs src ^long k ^long C ^long sc ^double w ^double l1]
  (dotimes [c C]
    (aset mu c (/ (+ (* (aget mu-share c) (aget h c) w) (aget smu c))
                  (+ w (aget tmu c)))))
  (let [ksc (* k sc)]
    (dotimes [c C]
      (let [yb (aget ybar c)
            floor (+ 1e-6 (* 0.1 yb))
            base (* (long c) ksc)]
        (dotimes [j k]
          (let [syoff (* (long (aget src j)) C)
                off (+ base (* (long j) sc))]
            (dotimes [q sc]
              (let [i (+ off q)
                    sb0 (aget ybarflat (+ syoff (mod q C)))
                    sb (if (> sb0 floor) sb0 floor)]
                (aset alpha i
                      (/ (+ (* (aget prior i) yb w) (aget sa i))
                         (+ (* w sb) (aget ta (+ (* (long j) sc) q)) l1))))))))))
  nil)

(defn refresh-node!
  [^doubles mu ^doubles alpha ^doubles smu ^doubles tmu ^doubles h ^doubles mu-share
   ^doubles sa ^doubles ta ^doubles prior ^doubles ybar ^doubles ybarflat
   ^longs src ^long k ^long C ^long sc ^double w ^double l1]
  (native [^doubles mu ^doubles alpha ^doubles smu ^doubles tmu ^doubles h
           ^doubles mu-share ^doubles sa ^doubles ta ^doubles prior
           ^doubles ybar ^doubles ybarflat ^longs src
           ^long k ^long C ^long sc ^double w ^double l1]
    (let [ksc (* k sc)]
      (dotimes [c C]
        (aset mu c (/ (+ (* (aget mu-share c) (aget h c) w) (aget smu c))
                      (+ w (aget tmu c)))))
      (dotimes [c C]
        (let [yb (aget ybar c)
              floor (+ 1e-6 (* 0.1 yb))
              base (* c ksc)]
          (dotimes [j k]
            (let [syoff (* (aget src j) C)
                  off (+ base (* j sc))]
              (dotimes [q sc]
                (let [i (+ off q)
                      sb0 (aget ybarflat (+ syoff (rem q C)))
                      sb (if (> sb0 floor) sb0 floor)]
                  (aset alpha i
                        (/ (+ (* (aget prior i) yb w) (aget sa i))
                           (+ (* w sb) (aget ta (+ (* j sc) q)) l1))))))))))
    nil))

;; --- learning E step -----------------------------------------------------------------------

(defn learn-pure!
  [^doubles y ^doubles own ^doubles r ^doubles alpha ^doubles sa ^doubles ta
   ^doubles obs-c ^doubles frac ^doubles rho-c ^doubles level-c ^doubles mu
   ^doubles smu ^doubles tmu ^doubles ybar ^doubles rs ^doubles hflat
   ^longs src ^longs ip ^doubles dp]
  (let [k (aget ip 0) C (aget ip 1) sc (aget ip 2)
        rho0 (aget dp 0) level0 (aget dp 1)
        cusum-forget (aget dp 2) cusum-level (aget dp 3)]
  (dotimes [c C]
    (let [s0 (aget rs c)
          s (if (> s0 1.0) 1.0 s0)]
      (aset rho-c c (if (> s 0.0) (- rho0 (* s (- rho0 cusum-forget))) rho0))
      (aset level-c c (if (> s 0.0) (- level0 (* s (- level0 cusum-level))) level0))))
  (let [rho-max (loop [c 0 mx rho0]
                  (if (< c C)
                    (let [rc (aget rho-c c)] (recur (inc c) (if (> rc mx) rc mx)))
                    mx))]
    (dotimes [c C]
      (aset obs-c c (+ (aget obs-c c) 1.0))
      (let [yc (aget y c)
            fl (Math/floor (+ yc 0.5))]
        (when (> (if (> yc fl) (- yc fl) (- fl yc)) 1e-9)
          (aset frac c 1.0)))
      (let [den (aget own c)]
        (aset r c (/ (aget y c) (if (> den 1e-9) den 1e-9)))))
    (dotimes [c C]
      (let [lr (aget level-c c)]
        (aset smu c (+ (* lr (aget smu c)) (* (aget r c) (aget mu c))))
        (aset tmu c (+ (* lr (aget tmu c)) 1.0))))
    (let [ksc (* k sc)]
      (dotimes [j k]
        (let [soff (* (aget src j) sc)
              joff (* j sc)]
          (dotimes [q sc]
            (let [hq (aget hflat (+ soff q))]
              (aset ta (+ joff q) (+ (* rho-max (aget ta (+ joff q))) hq))
              (when (not= hq 0.0)
                (dotimes [c C]
                  (let [rc (aget rho-c c)
                        i (+ (* c ksc) joff q)]
                    (aset sa i (+ (* rc (aget sa i))
                                  (* (* (aget r c) (aget alpha i)) hq)))))))))))
    (dotimes [c C]
      (let [rc (aget rho-c c)]
        (aset ybar c (+ (* rc (aget ybar c)) (* (- 1.0 rc) (aget y c)))))))
  nil))

(defn learn-node!
  [^doubles y ^doubles own ^doubles r ^doubles alpha ^doubles sa ^doubles ta
   ^doubles obs-c ^doubles frac ^doubles rho-c ^doubles level-c ^doubles mu
   ^doubles smu ^doubles tmu ^doubles ybar ^doubles rs ^doubles hflat
   ^longs src ^longs ip ^doubles dp]
  (native [^doubles y ^doubles own ^doubles r ^doubles alpha ^doubles sa
           ^doubles ta ^doubles obs-c ^doubles frac ^doubles rho-c ^doubles level-c
           ^doubles mu ^doubles smu ^doubles tmu ^doubles ybar ^doubles rs
           ^doubles hflat ^longs src ^longs ip ^doubles dp]
    (let [k (aget ip 0) C (aget ip 1) sc (aget ip 2)
          rho0 (aget dp 0) level0 (aget dp 1)
          cusum-forget (aget dp 2) cusum-level (aget dp 3)
          ksc (* k sc)]
      (dotimes [c C]
        (let [s0 (aget rs c)
              s (if (> s0 1.0) 1.0 s0)]
          (aset rho-c c (if (> s 0.0) (- rho0 (* s (- rho0 cusum-forget))) rho0))
          (aset level-c c (if (> s 0.0) (- level0 (* s (- level0 cusum-level))) level0))))
      (let [rho-max (loop [c 0 mx rho0]
                      (if (< c C)
                        (let [rc (aget rho-c c)] (recur (inc c) (if (> rc mx) rc mx)))
                        mx))]
        (dotimes [c C]
          (aset obs-c c (+ (aget obs-c c) 1.0))
          (let [yc (aget y c)
                fl (Math/floor (+ yc 0.5))
                d (if (> yc fl) (- yc fl) (- fl yc))]
            (when (> d 1e-9)
              (aset frac c 1.0)))
          (let [den (aget own c)]
            (aset r c (/ (aget y c) (if (> den 1e-9) den 1e-9)))))
        (dotimes [c C]
          (let [lr (aget level-c c)]
            (aset smu c (+ (* lr (aget smu c)) (* (aget r c) (aget mu c))))
            (aset tmu c (+ (* lr (aget tmu c)) 1.0))))
        (dotimes [j k]
          (let [soff (* (aget src j) sc)
                joff (* j sc)]
            (dotimes [q sc]
              (let [hq (aget hflat (+ soff q))]
                (aset ta (+ joff q) (+ (* rho-max (aget ta (+ joff q))) hq))
                (when (not= hq 0.0)
                  (dotimes [c C]
                    (let [rc (aget rho-c c)
                          i (+ (* c ksc) joff q)]
                      (aset sa i (+ (* rc (aget sa i))
                                    (* (* (aget r c) (aget alpha i)) hq))))))))))
        (dotimes [c C]
          (let [rc (aget rho-c c)]
            (aset ybar c (+ (* rc (aget ybar c)) (* (- 1.0 rc) (aget y c))))))))
    nil))

;; --- CUSUM ---------------------------------------------------------------------------------

(defn update-cusum-pure!
  [^doubles y ^doubles lam ^doubles sp ^doubles sn ^doubles strength
   ^longs flags ^doubles obs-c ^doubles disp ^longs ip ^doubles dp]
  (let [C (aget ip 0) bin (aget ip 1) warmup (aget ip 2)
        k (aget dp 0) h (aget dp 1) dpos (aget dp 2)]
    (dotimes [c C]
      (let [pred (aget lam c)
            pred (if (> pred 0.0) pred 0.0)
            yc (aget y c)
            base (let [d (aget disp c)] (if (> d 1.0) d 1.0))
            dscale (if (= dpos 1.0) base (Math/pow base dpos))
            resid (/ (* 2.0 (- (Math/sqrt (+ yc 0.375))
                               (Math/sqrt (+ pred 0.375))))
                     dscale)
            sp' (+ (aget sp c) resid (- k))
            sp' (if (> sp' 0.0) sp' 0.0)
            sn' (+ (aget sn c) (- resid) (- k))
            sn' (if (> sn' 0.0) sn' 0.0)]
        (when-not (< (aget obs-c c) warmup)
          (if (or (>= sp' h) (>= sn' h))
            (do (aset flags c bin)
                (aset strength c 1.0)
                (aset sp c 0.0)
                (aset sn c 0.0))
            (do (aset sp c sp')
                (aset sn c sn')))))))
  nil)

(defn update-cusum!
  [^doubles y ^doubles lam ^doubles sp ^doubles sn ^doubles strength
   ^longs flags ^doubles obs-c ^doubles disp ^longs ip ^doubles dp]
  (native [^doubles y ^doubles lam ^doubles sp ^doubles sn ^doubles strength
           ^longs flags ^doubles obs-c ^doubles disp ^longs ip ^doubles dp]
    (let [C (aget ip 0) bin (aget ip 1) warmup (aget ip 2)
          k (aget dp 0) h (aget dp 1) dpos (aget dp 2)]
      (dotimes [c C]
        (let [pred0 (aget lam c)
              pred (if (> pred0 0.0) pred0 0.0)
              yc (aget y c)
              base0 (aget disp c)
              base (if (> base0 1.0) base0 1.0)
              dscale (if (= dpos 1.0) base (Math/pow base dpos))
              resid (/ (* 2.0 (- (Math/sqrt (+ yc 0.375))
                                 (Math/sqrt (+ pred 0.375))))
                       dscale)
              sp0 (+ (aget sp c) resid (- k))
              sp' (if (> sp0 0.0) sp0 0.0)
              sn0 (+ (aget sn c) (- resid) (- k))
              sn' (if (> sn0 0.0) sn0 0.0)]
          (when-not (< (aget obs-c c) warmup)
            (if (or (>= sp' h) (>= sn' h))
              (do (aset flags c bin)
                  (aset strength c 1.0)
                  (aset sp c 0.0)
                  (aset sn c 0.0))
              (do (aset sp c sp')
                  (aset sn c sn')))))))
    nil))

;; --- insertion sort indices by rank --------------------------------------------------------

(defn sort-idxs-by-rank-pure!
  [^longs xs ^long m ^longs rank]
  (loop [i 1]
    (if (< i m)
      (let [v (aget xs i)
            j (loop [j i]
                (if (and (> j 0) (> (aget rank (aget xs (dec j))) (aget rank v)))
                  (do (aset xs j (aget xs (dec j))) (recur (dec j)))
                  j))]
        (aset xs j v)
        (recur (inc i)))
      nil))
  nil)

(defn sort-idxs-by-rank!
  [^longs xs ^long m ^longs rank]
  (native [^longs xs ^long m ^longs rank]
    (loop [i 1]
      (if (< i m)
        (let [v (aget xs i)
              j (loop [j i]
                  (if (and (> j 0)
                           (> (aget rank (aget xs (dec j))) (aget rank v)))
                    (do (aset xs j (aget xs (dec j))) (recur (dec j)))
                    j))]
          (aset xs j v)
          (recur (inc i)))
        nil))
    nil))

;; --- projected rate into a flat rate buffer (predict-rates / sim rate) ----------------------

(defn rate-node-pure!
  [^doubles ratesflat ^doubles hflat ^doubles ybarflat ^doubles alpha ^doubles mu
   ^doubles ybar ^doubles kappa ^doubles lo ^doubles lc
   ^longs src ^longs ch ^long nch ^long idx ^long k ^long C ^long sc
   ^double max-growth ^double max-branching]
  (let [ksc (* k sc)]
    (dotimes [c C]
      (let [total (loop [j 0 acc 0.0]
                    (if (< j k)
                      (let [syoff (* (long (aget src j)) C)
                            off (+ (* (long c) ksc) (* (long j) sc))]
                        (recur (inc j)
                               (loop [q 0 acc acc]
                                 (if (< q sc)
                                   (recur (inc q)
                                          (+ acc (* (aget alpha (+ off q))
                                                    (aget ybarflat (+ syoff (rem q C))))))
                                   acc))))
                      acc))
            share (/ total (if (> (aget ybar c) 1e-9) (aget ybar c) 1e-9))
            over? (> share max-branching)
            f (if over? (/ max-branching share) 1.0)
            mu-c (if over?
                   (+ (aget mu c) (* (- share max-branching) (aget ybar c)))
                   (aget mu c))
            own0 (loop [j 0 acc mu-c]
                   (if (< j k)
                     (let [soff (* (long (aget src j)) sc)
                           off (+ (* (long c) ksc) (* (long j) sc))]
                       (recur (inc j)
                              (loop [q 0 acc acc]
                                (if (< q sc)
                                  (recur (inc q)
                                         (+ acc (* (* f (aget alpha (+ off q)))
                                                   (aget hflat (+ soff q)))))
                                  acc))))
                     acc))
            growth-cap (* max-growth (+ 1.0 (aget ybar c)))
            own (let [v (if (< own0 0.0) 0.0 own0)]
                  (if (> v growth-cap) growth-cap v))
            res (if (zero? nch)
                  own
                  (let [cs (loop [j 0 acc 0.0]
                             (if (< j nch)
                               (recur (inc j)
                                      (+ acc (aget ratesflat (+ (* (long (aget ch j)) C) c))))
                               acc))
                        l1 (aget lo c)
                        l2 (aget lc c)
                        widx (/ l2 (+ l1 l2 1e-12))
                        b (* (aget kappa c) cs)
                        v (+ (* widx own) (* (- 1.0 widx) b))]
                    (if (< v 0.0) 0.0 (if (> v growth-cap) growth-cap v))))]
        (aset ratesflat (+ (* idx C) c) res))))
  nil)

(defn rate-node!
  [^doubles ratesflat ^doubles hflat ^doubles ybarflat ^doubles alpha ^doubles mu
   ^doubles ybar ^doubles kappa ^doubles lo ^doubles lc
   ^longs src ^longs ch ^long nch ^long idx ^long k ^long C ^long sc
   ^double max-growth ^double max-branching]
  (native [^doubles ratesflat ^doubles hflat ^doubles ybarflat ^doubles alpha
           ^doubles mu ^doubles ybar ^doubles kappa ^doubles lo ^doubles lc
           ^longs src ^longs ch ^long nch ^long idx ^long k ^long C ^long sc
           ^double max-growth ^double max-branching]
    (let [ksc (* k sc)]
      (dotimes [c C]
        (let [total (loop [j 0 acc 0.0]
                      (if (< j k)
                        (let [syoff (* (aget src j) C)
                              off (+ (* c ksc) (* j sc))]
                          (recur (inc j)
                                 (loop [q 0 acc acc]
                                   (if (< q sc)
                                     (recur (inc q)
                                            (+ acc (* (aget alpha (+ off q))
                                                      (aget ybarflat (+ syoff (rem q C))))))
                                     acc))))
                        acc))
              ybc (aget ybar c)
              share (/ total (if (> ybc 1e-9) ybc 1e-9))
              over? (> share max-branching)
              f (if over? (/ max-branching share) 1.0)
              mu-c (if over?
                     (+ (aget mu c) (* (- share max-branching) ybc))
                     (aget mu c))
              own0 (loop [j 0 acc mu-c]
                     (if (< j k)
                       (let [soff (* (aget src j) sc)
                             off (+ (* c ksc) (* j sc))]
                         (recur (inc j)
                                (loop [q 0 acc acc]
                                  (if (< q sc)
                                    (recur (inc q)
                                           (+ acc (* (* f (aget alpha (+ off q)))
                                                     (aget hflat (+ soff q)))))
                                    acc))))
                       acc))
              growth-cap (* max-growth (+ 1.0 ybc))
              own (let [v (if (< own0 0.0) 0.0 own0)]
                    (if (> v growth-cap) growth-cap v))
              res (if (= nch 0)
                    own
                    (let [cs (loop [j 0 acc 0.0]
                               (if (< j nch)
                                 (recur (inc j)
                                        (+ acc (aget ratesflat (+ (* (aget ch j) C) c))))
                                 acc))
                          l1 (aget lo c)
                          l2 (aget lc c)
                          widx (/ l2 (+ l1 l2 1e-12))
                          b (* (aget kappa c) cs)
                          v (+ (* widx own) (* (- 1.0 widx) b))]
                      (if (< v 0.0) 0.0 (if (> v growth-cap) growth-cap v))))]
          (aset ratesflat (+ (* idx C) c) res))))
    nil))

;; --- RNG samplers (bit-exact ports of augur.math draws) -------------------------------------

(def ^:private tiny 1e-300)

(defn rng-next-pure! ^double [^doubles g]
  (let [p1 (- (* 1403580.0 (aget g 1)) (* 810728.0 (aget g 0)))
        p1 (- p1 (* 4294967087.0 (Math/floor (/ p1 4294967087.0))))
        p2 (- (* 527612.0 (aget g 5)) (* 1370589.0 (aget g 3)))
        p2 (- p2 (* 4294944443.0 (Math/floor (/ p2 4294944443.0))))]
    (aset g 0 (aget g 1)) (aset g 1 (aget g 2)) (aset g 2 p1)
    (aset g 3 (aget g 4)) (aset g 4 (aget g 5)) (aset g 5 p2)
    (if (<= p1 p2)
      (* (+ (- p1 p2) 4294967087.0) 2.328306549295727688e-10)
      (* (- p1 p2) 2.328306549295727688e-10))))

(defn rng-normal-pure! ^double [^doubles g]
  (let [u (Math/max tiny (rng-next-pure! g))
        v (rng-next-pure! g)]
    (* (Math/sqrt (* -2.0 (Math/log u))) (Math/cos (* 6.283185307179586 v)))))

(defn rng-gamma-ge1-pure! ^double [^doubles g ^double shape ^double scale]
  (let [d (- shape (/ 1.0 3.0))
        c (/ 1.0 (Math/sqrt (* 9.0 d)))]
    (loop []
      (let [x (rng-normal-pure! g)
            v (+ 1.0 (* c x))]
        (if (<= v 0.0)
          (recur)
          (let [v (* v v v)
                u (rng-next-pure! g)]
            (if (or (< u (- 1.0 (* 0.0331 x x x x)))
                    (< (Math/log (Math/max tiny u))
                       (+ (* 0.5 x x) (* d (- 1.0 (- v (Math/log v)))))))
              (* d v scale)
              (recur))))))))

(defn rng-gamma-pure! ^double [^doubles g ^double shape ^double scale]
  (cond
    (<= shape 0.0) 0.0
    (< shape 1.0) (* (rng-gamma-ge1-pure! g (+ shape 1.0) scale)
                     (Math/pow (Math/max tiny (rng-next-pure! g)) (/ 1.0 shape)))
    :else (rng-gamma-ge1-pure! g shape scale)))

(defn rng-poisson-pure! ^long [^doubles g ^double lam]
  (cond
    (<= lam 0.0) 0
    (> lam 50.0) (Math/max 0 (Math/round (+ lam (* (Math/sqrt lam) (rng-normal-pure! g)))))
    :else (let [l (Math/exp (- lam))]
            (loop [k 0 p (rng-next-pure! g)]
              (if (<= p l) k (recur (inc k) (* p (rng-next-pure! g))))))))

(defn rng-neg-binomial-pure! ^double [^doubles g ^double mean ^double phi]
  (cond
    (<= mean 0.0) 0.0
    (<= phi (+ 1.0 1e-9)) (double (rng-poisson-pure! g mean))
    :else (let [r (/ mean (- phi 1.0))]
            (double (rng-poisson-pure! g (rng-gamma-pure! g r (/ mean r)))))))

(defnative n-next! [g]
  (let [p1 (- (* 1403580.0 (aget g 1)) (* 810728.0 (aget g 0)))
        p1 (- p1 (* 4294967087.0 (Math/floor (/ p1 4294967087.0))))
        p2 (- (* 527612.0 (aget g 5)) (* 1370589.0 (aget g 3)))
        p2 (- p2 (* 4294944443.0 (Math/floor (/ p2 4294944443.0))))]
    (aset g 0 (aget g 1)) (aset g 1 (aget g 2)) (aset g 2 p1)
    (aset g 3 (aget g 4)) (aset g 4 (aget g 5)) (aset g 5 p2)
    (if (<= p1 p2)
      (* (+ (- p1 p2) 4294967087.0) 2.328306549295727688e-10)
      (* (- p1 p2) 2.328306549295727688e-10))))

(defnative n-normal! [g]
  (let [u0 (n-next! g)
        u (if (> u0 1e-300) u0 1e-300)
        v (n-next! g)]
    (* (Math/sqrt (* -2.0 (Math/log u))) (Math/cos (* 6.283185307179586 v)))))

(defnative n-gamma-ge1! [g shape scale]
  (let [d (- shape (/ 1.0 3.0))
        c (/ 1.0 (Math/sqrt (* 9.0 d)))]
    (loop []
      (let [x (n-normal! g)
            v (+ 1.0 (* c x))]
        (if (<= v 0.0)
          (recur)
          (let [v (* (* v v) v)
                u (n-next! g)
                c1 (- 1.0 (* (* (* (* 0.0331 x) x) x) x))
                pass (if (< u c1)
                       true
                       (let [uu (if (> u 1e-300) u 1e-300)
                             lv (Math/log v)]
                         (< (Math/log uu)
                            (+ (* 0.5 x x) (* d (- 1.0 (- v lv)))))))]
            (if pass (* (* d v) scale) (recur))))))))

(defnative n-gamma! [g shape scale]
  (if (<= shape 0.0)
    0.0
    (if (< shape 1.0)
      (let [base (n-gamma-ge1! g (+ shape 1.0) scale)
            u0 (n-next! g)
            u (if (> u0 1e-300) u0 1e-300)]
        (* base (Math/pow u (/ 1.0 shape))))
      (n-gamma-ge1! g shape scale))))

(defnative n-poisson! [g lam]
  (if (<= lam 0.0)
    0
    (if (> lam 50.0)
      (let [z (+ lam (* (Math/sqrt lam) (n-normal! g)))
            r (Math/floor (+ z 0.5))]
        (if (> r 0.0) (long r) 0))
      (let [l (Math/exp (- lam))]
        (loop [k 0 p (n-next! g)]
          (if (<= p l) k (recur (inc k) (* p (n-next! g)))))))))

(defnative n-neg-binomial! [g mean phi]
  (cond
    (<= mean 0.0) 0.0
    (<= phi (+ 1.0 1e-9)) (double (n-poisson! g mean))
    :else (let [r (/ mean (- phi 1.0))]
            (double (n-poisson! g (n-gamma! g r (/ mean r)))))))

;; --- one-step / multistep count drawing -----------------------------------------------------

(defn draw-samples-pure!
  "Fill `out` with `sims` draws: mode 0 negative binomial, mode 1
  dispersion-scaled Poisson with stochastic rounding, mode 2 zero-inflated
  Gamma, mode 3 zero-inflated point mass at `mean-p`."
  [^doubles g ^doubles out ^long sims ^long mode
   ^double lam ^double phi ^double q ^double mean-p ^double shape ^double scale]
  (dotimes [i sims]
    (aset out i
          (double
           (case (int mode)
             0 (rng-neg-binomial-pure! g lam phi)
             1 (if (<= lam 0.0)
                 0.0
                 (let [base (double (rng-poisson-pure! g lam))
                       s (Math/sqrt phi)
                       v (Math/max 0.0 (+ lam (* s (- base lam))))
                       fl (Math/floor v)
                       fr (- v fl)]
                   (if (> (rng-next-pure! g) fr) fl (inc fl))))
             2 (let [u (rng-next-pure! g)]
                 (if (> u q)
                   0.0
                   (if (<= lam 0.0)
                     0.0
                     (Math/max 0.0 (rng-gamma-pure! g shape scale)))))
             3 (let [u (rng-next-pure! g)]
                 (if (or (> u q) (<= lam 0.0)) 0.0 mean-p))))))
  nil)

(defn draw-samples!
  [^doubles g ^doubles out ^long sims ^long mode
   ^double lam ^double phi ^double q ^double mean-p ^double shape ^double scale]
  (native [^doubles g ^doubles out ^long sims ^long mode
           ^double lam ^double phi ^double q ^double mean-p ^double shape ^double scale]
    (if (= mode 0)
      (dotimes [i sims]
        (aset out i (n-neg-binomial! g lam phi)))
      (if (= mode 1)
        (if (<= lam 0.0)
          (do (dotimes [i sims] (aset out i 0.0)) nil)
          (let [s (Math/sqrt phi)]
            (dotimes [i sims]
              (let [base (double (n-poisson! g lam))
                    v0 (+ lam (* s (- base lam)))
                    v (if (> v0 0.0) v0 0.0)
                    fl (Math/floor v)
                    fr (- v fl)
                    u (n-next! g)]
                (aset out i (if (> u fr) fl (+ fl 1.0)))))))
        (if (= mode 2)
          (dotimes [i sims]
            (let [u (n-next! g)]
              (aset out i
                    (if (> u q)
                      0.0
                      (if (<= lam 0.0)
                        0.0
                        (let [gv (n-gamma! g shape scale)]
                          (if (> gv 0.0) gv 0.0)))))))
          (dotimes [i sims]
            (let [u (n-next! g)]
              (aset out i
                    (if (or (> u q) (<= lam 0.0)) 0.0 mean-p)))))))
    nil))

;; --- calibrated exceedance probability and batched step draws -------------------------------

(defn raw-p-pure ^double [^double lam ^double phi]
  (if (<= lam 0.0)
    0.0
    (let [p (if (> phi (+ 1.0 1e-9))
              (let [r (/ lam (- phi 1.0))]
                (- 1.0 (Math/exp (- (* r (Math/log phi))))))
              (- 1.0 (Math/exp (- lam))))]
      (Math/min 1.0 (Math/max 0.0 p)))))

(defn calibrated-p-pure
  "Exact reference for holon.lattice.model/calibrated-p-any from flat
  calibration arrays (node/channel offset base)."
  ^double [^doubles caln ^doubles calpos ^double scale ^long off
           ^doubles edges ^double shrink ^long K ^double raw-p
           ^doubles sy ^doubles sw ^longs st]
  (let [b (loop [i 0] (if (< i K) (if (<= raw-p (aget edges i)) i (recur (inc i))) (dec K)))]
    (dotimes [i K]
      (let [ni (* scale (aget caln (+ off i)))
            pi (* scale (aget calpos (+ off i)))
            raw (if (= i b)
                  raw-p
                  (let [lo (if (zero? i) 0.0 (aget edges (dec i)))]
                    (* 0.5 (+ lo (aget edges i)))))]
        (aset sy i (/ (+ pi (* shrink raw)) (Math/max 1e-12 (+ ni shrink))))
        (aset sw i (+ shrink (* scale (aget caln (+ off i)))))
        (aset st i i)))
    ;; PAV (port of augur.calibrate/isotonic)
    (loop [i 0]
      (when (< i K)
        (let [k (inc (aget st i))]
          (when (< k K)
            (if (< (aget sy i) (aget sy k))
              (recur k)
              (let [i' (loop [k k
                              swy (* (aget sw i) (aget sy i))
                              swv (aget sw i)]
                         (let [prev (aget sy k)
                               swy (+ swy (* (aget sw k) (aget sy k)))
                               swv (+ swv (aget sw k))
                               k2 (inc (aget st k))]
                           (if (or (= k2 K) (< prev (aget sy k2)))
                             (do (aset sy i (/ swy swv))
                                 (aset sw i swv)
                                 (aset st i (dec k2))
                                 (aset st (dec k2) i)
                                 (if (> i 0) (aget st (dec i)) i))
                             (recur k2 swy swv))))]
                (recur i')))))))
    (loop [i 0]
      (when (< i K)
        (let [k (inc (aget st i))]
          (loop [j (inc i)]
            (when (< j k)
              (aset sy j (aget sy i))
              (recur (inc j))))
          (recur k))))
    (aget sy b)))

(defn- draw-one-fast-pure!
  ^double [^doubles g ^double lam ^double phi ^double frac ^double scale
           ^doubles calnflat ^doubles calposflat ^longs ip ^doubles dpar
           ^long off ^doubles edges ^doubles sy ^doubles sw ^longs st]
  (let [K (aget ip 1) calib? (= 1 (aget ip 3))
        shrink (aget dpar 0) dmin (aget dpar 1) dmax (aget dpar 2)
        lam (if (> lam 0.0) lam 0.0)
        phi (let [x (if (> phi dmax) dmax phi)] (if (< x dmin) dmin x))
        integer? (< frac 0.5)]
    (double
     (if integer?
       (if (> phi (+ 1.0 1e-9))
         (rng-neg-binomial-pure! g lam phi)
         (if (<= lam 0.0)
           0.0
           (let [base0 (double (rng-poisson-pure! g lam))
                 s (Math/sqrt phi)
                 v0 (+ lam (* s (- base0 lam)))
                 v (if (> v0 0.0) v0 0.0)
                 fl (Math/floor v)
                 fr (- v fl)
                 u (rng-next-pure! g)]
             (if (> u fr) fl (+ fl 1.0)))))
       (let [raw-p (if (<= lam 0.0)
                     0.0
                     (let [p (if (> phi (+ 1.0 1e-9))
                               (let [r (/ lam (- phi 1.0))]
                                 (- 1.0 (Math/exp (- (* r (Math/log phi))))))
                               (- 1.0 (Math/exp (- lam))))]
                       (Math/min 1.0 (Math/max 0.0 p))))
             q0 (if calib?
                  (calibrated-p-pure calnflat calposflat scale off
                                     edges shrink K raw-p sy sw st)
                  raw-p)
             q (Math/min 0.999999 (Math/max 1e-6 q0))
             u (rng-next-pure! g)]
         (if (> u q)
           0.0
           (if (<= lam 0.0)
             0.0
             (let [mean-p (/ lam q)
                   var-p (- (/ (* phi lam) q)
                            (* lam lam (/ (- 1.0 q) (* q q))))
                   var-p (Math/max (* 1e-8 mean-p mean-p) var-p)]
               (if (< var-p (* 1e-12 mean-p mean-p))
                 mean-p
                 (let [shape (/ (* mean-p mean-p) var-p)
                       scale (/ var-p mean-p)]
                   (Math/max 0.0 (rng-gamma-pure! g shape scale))))))))))))

(defn draw-step-fast-pure!
  "One bin of draws for every node/channel in `order`, consuming the RNG
  in the exact sim -> node -> channel order of the reference multistep loop.
  `ratesflat` and scratch `yflat` are n*C; `dispflat`, `fracflat`,
  `calscale` are n*C; `calnflat`/`calposflat` are n*C*K."
  [^doubles g ^doubles ratesflat ^doubles yflat ^longs order ^long norder
   ^longs ip ^doubles dpar ^doubles dispflat ^doubles fracflat
   ^doubles calnflat ^doubles calposflat ^doubles calscale
   ^doubles edges ^doubles sy ^doubles sw ^longs st]
  (let [C (aget ip 0) K (aget ip 1)]
    (dotimes [oi norder]
      (let [idx (aget order oi)
            base (* idx C)]
        (dotimes [c C]
          (let [bc (+ base c)
                v (draw-one-fast-pure!
                   g (aget ratesflat bc) (aget dispflat bc) (aget fracflat bc)
                   (aget calscale bc) calnflat calposflat ip dpar
                   (* bc K) edges sy sw st)]
            (aset yflat bc v))))))
  nil)

(defnative n-calibrated-p [calnflat calposflat scale off edges shrink K raw-p sy sw st]
  (let [b (loop [ii 0]
            (if (< ii K)
              (if (<= raw-p (aget edges ii)) ii (recur (inc ii)))
              (dec K)))]
    (dotimes [ii K]
      (let [ni (* scale (aget calnflat (+ off ii)))
            pi (* scale (aget calposflat (+ off ii)))
            raw (if (= ii b)
                  raw-p
                  (let [lo (if (= ii 0) 0.0 (aget edges (dec ii)))]
                    (* 0.5 (+ lo (aget edges ii)))))]
        (aset sy ii (/ (+ pi (* shrink raw))
                       (if (> (+ ni shrink) 1e-12) (+ ni shrink) 1e-12)))
        (aset sw ii (+ shrink (* scale (aget calnflat (+ off ii)))))
        (aset st ii ii)))
    (loop [ii 0]
      (when (< ii K)
        (let [kk (inc (aget st ii))]
          (when (< kk K)
            (if (< (aget sy ii) (aget sy kk))
              (recur kk)
              (let [i2 (loop [kk kk
                              swy (* (aget sw ii) (aget sy ii))
                              swv (aget sw ii)]
                         (let [prev (aget sy kk)
                               swy (+ swy (* (aget sw kk) (aget sy kk)))
                               swv (+ swv (aget sw kk))
                               k2 (inc (aget st kk))]
                           (if (or (= k2 K) (< prev (aget sy k2)))
                             (do (aset sy ii (/ swy swv))
                                 (aset sw ii swv)
                                 (aset st ii (dec k2))
                                 (aset st (dec k2) ii)
                                 (if (> ii 0) (aget st (dec ii)) ii))
                             (recur k2 swy swv))))]
                (recur i2)))))))
    (loop [ii 0]
      (when (< ii K)
        (let [kk (inc (aget st ii))]
          (loop [j (inc ii)]
            (when (< j kk)
              (aset sy j (aget sy ii))
              (recur (inc j))))
          (recur kk))))
    (aget sy b)))

(defnative n-draw-channel [g lam0 phi0 frac scale calnflat calposflat ip dpar off edges sy sw st]
  (let [K (aget ip 1) calib? (= 1 (aget ip 3))
        shrink (aget dpar 0) dmin (aget dpar 1) dmax (aget dpar 2)
        lam (if (> lam0 0.0) lam0 0.0)
        phi (let [x (if (> phi0 dmax) dmax phi0)] (if (< x dmin) dmin x))]
    (if (< frac 0.5)
      (if (> phi (+ 1.0 1e-9))
        (n-neg-binomial! g lam phi)
        (if (<= lam 0.0)
          0.0
          (let [base0 (double (n-poisson! g lam))
                s (Math/sqrt phi)
                v0 (+ lam (* s (- base0 lam)))
                v (if (> v0 0.0) v0 0.0)
                fl (Math/floor v)
                fr (- v fl)
                u (n-next! g)]
            (if (> u fr) fl (+ fl 1.0)))))
      (let [raw-p (if (<= lam 0.0)
                    0.0
                    (let [p (if (> phi (+ 1.0 1e-9))
                              (let [r (/ lam (- phi 1.0))]
                                (- 1.0 (Math/exp (- (* r (Math/log phi))))))
                              (- 1.0 (Math/exp (- lam))))]
                      (if (> p 1.0) 1.0 (if (< p 0.0) 0.0 p))))
            q0 (if calib?
                 (n-calibrated-p calnflat calposflat scale off edges shrink K raw-p sy sw st)
                 raw-p)
            q (let [x (if (< q0 1e-6) 1e-6 q0)] (if (> x 0.999999) 0.999999 x))
            u (n-next! g)]
        (if (> u q)
          0.0
          (if (<= lam 0.0)
            0.0
            (let [mean-p (/ lam q)
                  var-p0 (- (/ (* phi lam) q)
                            (* lam lam (/ (- 1.0 q) (* q q))))
                  vmin (* 1e-8 mean-p mean-p)
                  var-p (if (> var-p0 vmin) var-p0 vmin)]
              (if (< var-p (* 1e-12 mean-p mean-p))
                mean-p
                (let [shape (/ (* mean-p mean-p) var-p)
                      scale2 (/ var-p mean-p)
                      gv (n-gamma! g shape scale2)]
                  (if (> gv 0.0) gv 0.0))))))))))

(defn draw-step-fast!
  [^doubles g ^doubles ratesflat ^doubles yflat ^longs order ^long norder
   ^longs ip ^doubles dpar ^doubles dispflat ^doubles fracflat
   ^doubles calnflat ^doubles calposflat ^doubles calscale
   ^doubles edges ^doubles sy ^doubles sw ^longs st]
  (native [^doubles g ^doubles ratesflat ^doubles yflat ^longs order
           ^long norder ^longs ip ^doubles dpar ^doubles dispflat
           ^doubles fracflat ^doubles calnflat ^doubles calposflat
           ^doubles calscale ^doubles edges ^doubles sy ^doubles sw
           ^longs st]
    (let [C (aget ip 0) K (aget ip 1)]
      (dotimes [oi norder]
        (let [idx (aget order oi)
              base (* idx C)]
          (dotimes [c C]
            (let [bc (+ base c)
                  v (n-draw-channel g
                                    (aget ratesflat bc) (aget dispflat bc)
                                    (aget fracflat bc) (aget calscale bc)
                                    calnflat calposflat ip dpar (* bc K)
                                    edges sy sw st)]
              (aset yflat bc v))))))
    nil))

;; --- batched projected rates for multi-step simulation -------------------------------------

(defn rate-step-batch-pure!
  [^doubles ratesflat ^doubles sim-hf ^doubles ybarflat ^doubles muflat
   ^doubles kappaflat ^doubles loflat ^doubles lcflat ^doubles alphaflat
   ^longs alphaoff ^longs srcflat ^longs srcoff ^longs srccnt
   ^longs chflat ^longs choff ^longs chcnt ^longs order ^longs ip
   ^doubles dpar]
  (let [C (aget ip 0) sc (aget ip 1) norder (aget ip 2)
        max-growth (aget dpar 0) max-branching (aget dpar 1)]
    (dotimes [oi norder]
      (let [idx (aget order oi)
            k (aget srccnt idx)
            aoff (aget alphaoff idx)
            so (aget srcoff idx)
            co (aget choff idx)
            nch (aget chcnt idx)
            obase (* idx C)]
        (dotimes [c C]
          (let [own-yb (aget ybarflat (+ obase c))
                ksc (* k sc)
                total (loop [j 0 acc 0.0]
                        (if (< j k)
                          (let [syoff (* (aget srcflat (+ so j)) C)
                                off (+ aoff (* c ksc) (* j sc))]
                            (recur (inc j)
                                   (loop [q 0 acc acc]
                                     (if (< q sc)
                                       (recur (inc q)
                                              (+ acc (* (aget alphaflat (+ off q))
                                                        (aget ybarflat (+ syoff (rem q C))))))
                                       acc))))
                          acc))
                share (/ total (if (> own-yb 1e-9) own-yb 1e-9))
                over? (> share max-branching)
                f (if over? (/ max-branching share) 1.0)
                mu-c (if over?
                       (+ (aget muflat (+ obase c)) (* (- share max-branching) own-yb))
                       (aget muflat (+ obase c)))
                own0 (loop [j 0 acc mu-c]
                       (if (< j k)
                         (let [soff (* (aget srcflat (+ so j)) sc)
                               off (+ aoff (* c ksc) (* j sc))]
                           (recur (inc j)
                                  (loop [q 0 acc acc]
                                    (if (< q sc)
                                      (recur (inc q)
                                             (+ acc (* (* f (aget alphaflat (+ off q)))
                                                       (aget sim-hf (+ soff q)))))
                                      acc))))
                         acc))
                growth-cap (* max-growth (+ 1.0 own-yb))
                own (let [v (if (< own0 0.0) 0.0 own0)]
                      (if (> v growth-cap) growth-cap v))
                res (if (zero? nch)
                      own
                      (let [cs (loop [j 0 acc 0.0]
                                 (if (< j nch)
                                   (recur (inc j)
                                          (+ acc (aget ratesflat (+ (* (aget chflat (+ co j)) C) c))))
                                   acc))
                            l1 (aget loflat (+ obase c))
                            l2 (aget lcflat (+ obase c))
                            widx (/ l2 (+ l1 l2 1e-12))
                            b (* (aget kappaflat (+ obase c)) cs)
                            v (+ (* widx own) (* (- 1.0 widx) b))]
                        (if (< v 0.0) 0.0 (if (> v growth-cap) growth-cap v))))]
            (aset ratesflat (+ obase c) res))))))
  nil)

(defn rate-step-batch!
  [^doubles ratesflat ^doubles sim-hf ^doubles ybarflat ^doubles muflat
   ^doubles kappaflat ^doubles loflat ^doubles lcflat ^doubles alphaflat
   ^longs alphaoff ^longs srcflat ^longs srcoff ^longs srccnt
   ^longs chflat ^longs choff ^longs chcnt ^longs order ^longs ip
   ^doubles dpar]
  (native [^doubles ratesflat ^doubles sim-hf ^doubles ybarflat
           ^doubles muflat ^doubles kappaflat ^doubles loflat ^doubles lcflat
           ^doubles alphaflat ^longs alphaoff ^longs srcflat ^longs srcoff
           ^longs srccnt ^longs chflat ^longs choff ^longs chcnt
           ^longs order ^longs ip ^doubles dpar]
    (let [C (aget ip 0) sc (aget ip 1) norder (aget ip 2)
          max-growth (aget dpar 0) max-branching (aget dpar 1)]
      (dotimes [oi norder]
        (let [idx (aget order oi)
              k (aget srccnt idx)
              aoff (aget alphaoff idx)
              so (aget srcoff idx)
              co (aget choff idx)
              nch (aget chcnt idx)
              obase (* idx C)]
          (dotimes [c C]
            (let [own-yb (aget ybarflat (+ obase c))
                  ksc (* k sc)
                  total (loop [j 0 acc 0.0]
                          (if (< j k)
                            (let [syoff (* (aget srcflat (+ so j)) C)
                                  off (+ aoff (* c ksc) (* j sc))]
                              (recur (inc j)
                                     (loop [q 0 acc acc]
                                       (if (< q sc)
                                         (recur (inc q)
                                                (+ acc (* (aget alphaflat (+ off q))
                                                          (aget ybarflat (+ syoff (rem q C))))))
                                         acc))))
                            acc))
                  share (/ total (if (> own-yb 1e-9) own-yb 1e-9))
                  over? (> share max-branching)
                  f (if over? (/ max-branching share) 1.0)
                  mu-c (if over?
                         (+ (aget muflat (+ obase c)) (* (- share max-branching) own-yb))
                         (aget muflat (+ obase c)))
                  own0 (loop [j 0 acc mu-c]
                         (if (< j k)
                           (let [soff (* (aget srcflat (+ so j)) sc)
                                 off (+ aoff (* c ksc) (* j sc))]
                             (recur (inc j)
                                    (loop [q 0 acc acc]
                                      (if (< q sc)
                                        (recur (inc q)
                                               (+ acc (* (* f (aget alphaflat (+ off q)))
                                                         (aget sim-hf (+ soff q)))))
                                        acc))))
                           acc))
                  growth-cap (* max-growth (+ 1.0 own-yb))
                  own (let [v (if (< own0 0.0) 0.0 own0)]
                        (if (> v growth-cap) growth-cap v))
                  res (if (= nch 0)
                        own
                        (let [cs (loop [j 0 acc 0.0]
                                   (if (< j nch)
                                     (recur (inc j)
                                            (+ acc (aget ratesflat (+ (* (aget chflat (+ co j)) C) c))))
                                     acc))
                              l1 (aget loflat (+ obase c))
                              l2 (aget lcflat (+ obase c))
                              widx (/ l2 (+ l1 l2 1e-12))
                              b (* (aget kappaflat (+ obase c)) cs)
                              v (+ (* widx own) (* (- 1.0 widx) b))]
                          (if (< v 0.0) 0.0 (if (> v growth-cap) growth-cap v))))]
              (aset ratesflat (+ obase c) res))))))
    nil))

;; --- batched history update and output accumulation ----------------------------------------

(defn history-step-batch-pure!
  [^doubles sim-hf ^doubles yflat ^longs order ^long norder ^longs ip ^doubles decays]
  (let [S (aget ip 0) C (aget ip 1) sc (aget ip 2)]
    (dotimes [oi norder]
      (let [idx (aget order oi)
            yb (* idx C)
            hb (* idx sc)]
        (dotimes [sidx S]
          (let [d (aget decays sidx)
                off (* sidx C)]
            (dotimes [c C]
              (let [hi (+ hb off c)]
                (aset sim-hf hi (+ (* d (aget sim-hf hi))
                                   (* (- 1.0 d) (aget yflat (+ yb c))))))))))))
  nil)

(defn history-step-batch!
  [^doubles sim-hf ^doubles yflat ^longs order ^long norder ^longs ip ^doubles decays]
  (native [^doubles sim-hf ^doubles yflat ^longs order ^long norder ^longs ip ^doubles decays]
    (let [S (aget ip 0) C (aget ip 1) sc (aget ip 2)]
      (dotimes [oi norder]
        (let [idx (aget order oi)
              yb (* idx C)
              hb (* idx sc)]
          (dotimes [sidx S]
            (let [d (aget decays sidx)
                  off (* sidx C)]
              (dotimes [c C]
                (let [hi (+ hb off c)]
                  (aset sim-hf hi (+ (* d (aget sim-hf hi))
                                     (* (- 1.0 d) (aget yflat (+ yb c))))))))))))
    nil))

(defn accumulate-totals-pure!
  [^doubles yflat ^doubles totflat ^longs outidxs ^longs outslots ^long nout
   ^long sim ^long C ^long sims]
  (dotimes [oi nout]
    (let [idx (aget outidxs oi)
          slot (aget outslots oi)
          yb (* idx C)]
      (dotimes [c C]
        (let [toff (+ (* (+ (* slot C) c) sims) sim)]
          (aset totflat toff (+ (aget totflat toff) (aget yflat (+ yb c))))))))
  nil)

(defn accumulate-totals!
  [^doubles yflat ^doubles totflat ^longs outidxs ^longs outslots ^long nout
   ^long sim ^long C ^long sims]
  (native [^doubles yflat ^doubles totflat ^longs outidxs ^longs outslots
           ^long nout ^long sim ^long C ^long sims]
    (dotimes [oi nout]
      (let [idx (aget outidxs oi)
            slot (aget outslots oi)
            yb (* idx C)]
        (dotimes [c C]
          (let [toff (+ (* (+ (* slot C) c) sims) sim)]
            (aset totflat toff (+ (aget totflat toff) (aget yflat (+ yb c))))))))
    nil))

;; --- precomputed projected rates for repeated forecast steps -------------------------------

(defn rate-step-precompute-pure!
  [^doubles ybarflat ^doubles muflat ^doubles kappaflat ^doubles loflat
   ^doubles lcflat ^doubles alphaflat ^longs alphaoff ^longs srcflat
   ^longs srcoff ^longs srccnt ^longs order ^long norder ^longs ip
   ^doubles dpar ^doubles mueff ^doubles gcap ^doubles widxflat
   ^doubles omwflat ^doubles effalpha]
  (let [C (aget ip 0) sc (aget ip 1)
        max-growth (aget dpar 0) max-branching (aget dpar 1)]
    (dotimes [oi norder]
      (let [idx (aget order oi)
            k (aget srccnt idx)
            aoff (aget alphaoff idx)
            so (aget srcoff idx)
            obase (* idx C)]
        (dotimes [c C]
          (let [bc (+ obase c)
                total (loop [j 0 acc 0.0]
                        (if (< j k)
                          (let [syoff (* (aget srcflat (+ so j)) C)
                                off (+ aoff (* c k sc) (* j sc))]
                            (recur (inc j)
                                   (loop [q 0 acc acc]
                                     (if (< q sc)
                                       (recur (inc q)
                                              (+ acc (* (aget alphaflat (+ off q))
                                                        (aget ybarflat (+ syoff (rem q C))))))
                                       acc))))
                          acc))
                yb (aget ybarflat bc)
                share (/ total (if (> yb 1e-9) yb 1e-9))
                over? (> share max-branching)
                f (if over? (/ max-branching share) 1.0)
                mu-c (if over?
                       (+ (aget muflat bc) (* (- share max-branching) yb))
                       (aget muflat bc))
                l1 (aget loflat bc)
                l2 (aget lcflat bc)
                w (/ l2 (+ l1 l2 1e-12))]
            (aset mueff bc mu-c)
            (aset gcap bc (* max-growth (+ 1.0 yb)))
            (aset widxflat bc w)
            (aset omwflat bc (- 1.0 w))
            (let [base (+ aoff (* c k sc))]
              (dotimes [q (* k sc)]
                (aset effalpha (+ base q) (* f (aget alphaflat (+ base q)))))))))))
  nil)

(defn rate-step-precompute!
  [^doubles ybarflat ^doubles muflat ^doubles kappaflat ^doubles loflat
   ^doubles lcflat ^doubles alphaflat ^longs alphaoff ^longs srcflat
   ^longs srcoff ^longs srccnt ^longs order ^long norder ^longs ip
   ^doubles dpar ^doubles mueff ^doubles gcap ^doubles widxflat
   ^doubles omwflat ^doubles effalpha]
  (native [^doubles ybarflat ^doubles muflat ^doubles kappaflat ^doubles loflat
           ^doubles lcflat ^doubles alphaflat ^longs alphaoff ^longs srcflat
           ^longs srcoff ^longs srccnt ^longs order ^long norder ^longs ip
           ^doubles dpar ^doubles mueff ^doubles gcap ^doubles widxflat
           ^doubles omwflat ^doubles effalpha]
    (let [C (aget ip 0) sc (aget ip 1)
          max-growth (aget dpar 0) max-branching (aget dpar 1)]
      (dotimes [oi norder]
        (let [idx (aget order oi)
              k (aget srccnt idx)
              aoff (aget alphaoff idx)
              so (aget srcoff idx)
              obase (* idx C)]
          (dotimes [c C]
            (let [bc (+ obase c)
                  total (loop [j 0 acc 0.0]
                          (if (< j k)
                            (let [syoff (* (aget srcflat (+ so j)) C)
                                  off (+ aoff (* c k sc) (* j sc))]
                              (recur (inc j)
                                     (loop [q 0 acc acc]
                                       (if (< q sc)
                                         (recur (inc q)
                                                (+ acc (* (aget alphaflat (+ off q))
                                                          (aget ybarflat (+ syoff (rem q C))))))
                                         acc))))
                            acc))
                  yb (aget ybarflat bc)
                  share (/ total (if (> yb 1e-9) yb 1e-9))
                  over? (> share max-branching)
                  f (if over? (/ max-branching share) 1.0)
                  mu-c (if over?
                         (+ (aget muflat bc) (* (- share max-branching) yb))
                         (aget muflat bc))
                  l1 (aget loflat bc)
                  l2 (aget lcflat bc)
                  w (/ l2 (+ l1 l2 1e-12))]
              (aset mueff bc mu-c)
              (aset gcap bc (* max-growth (+ 1.0 yb)))
              (aset widxflat bc w)
              (aset omwflat bc (- 1.0 w))
              (let [base (+ aoff (* c k sc))]
                (dotimes [q (* k sc)]
                  (aset effalpha (+ base q) (* f (aget alphaflat (+ base q))))))))))))
    nil)

(defn rate-step-pre-pure!
  [^doubles ratesflat ^doubles sim-hf ^doubles mueff ^doubles gcap
   ^doubles kappaflat ^doubles widxflat ^doubles omwflat ^doubles effalpha ^longs alphaoff
   ^longs srcflat ^longs srcoff ^longs srccnt ^longs chflat ^longs choff
   ^longs chcnt ^longs order ^longs ip]
  (let [C (aget ip 0) sc (aget ip 1) norder (aget ip 2)]
    (dotimes [oi norder]
      (let [idx (aget order oi)
            k (aget srccnt idx)
            aoff (aget alphaoff idx)
            so (aget srcoff idx)
            co (aget choff idx)
            nch (aget chcnt idx)
            obase (* idx C)]
        (dotimes [c C]
          (let [bc (+ obase c)
                own0 (loop [j 0 acc (aget mueff bc)]
                       (if (< j k)
                         (let [soff (* (aget srcflat (+ so j)) sc)
                               off (+ aoff (* c k sc) (* j sc))]
                           (recur (inc j)
                                  (loop [q 0 acc acc]
                                    (if (< q sc)
                                      (recur (inc q)
                                             (+ acc (* (aget effalpha (+ off q))
                                                       (aget sim-hf (+ soff q)))))
                                      acc))))
                         acc))
                gc (aget gcap bc)
                own0 (if (< own0 0.0) 0.0 own0)
                own (if (> own0 gc) gc own0)
                res (if (= nch 0)
                      own
                      (let [cs (loop [j 0 acc 0.0]
                                 (if (< j nch)
                                   (recur (inc j)
                                          (+ acc (aget ratesflat (+ (* (aget chflat (+ co j)) C) c))))
                                   acc))
                            b (* (aget kappaflat bc) cs)
                            v (+ (* (aget widxflat bc) own) (* (aget omwflat bc) b))]
                        (if (< v 0.0) 0.0 (if (> v gc) gc v))))]
            (aset ratesflat bc res))))))
  nil)

(defn rate-step-pre!
  [^doubles ratesflat ^doubles sim-hf ^doubles mueff ^doubles gcap
   ^doubles kappaflat ^doubles widxflat ^doubles omwflat ^doubles effalpha ^longs alphaoff
   ^longs srcflat ^longs srcoff ^longs srccnt ^longs chflat ^longs choff
   ^longs chcnt ^longs order ^longs ip]
  (native [^doubles ratesflat ^doubles sim-hf ^doubles mueff ^doubles gcap
           ^doubles kappaflat ^doubles widxflat ^doubles omwflat ^doubles effalpha ^longs alphaoff
           ^longs srcflat ^longs srcoff ^longs srccnt ^longs chflat ^longs choff
           ^longs chcnt ^longs order ^longs ip]
    (let [C (aget ip 0) sc (aget ip 1) norder (aget ip 2)]
      (dotimes [oi norder]
        (let [idx (aget order oi)
              k (aget srccnt idx)
              aoff (aget alphaoff idx)
              so (aget srcoff idx)
              co (aget choff idx)
              nch (aget chcnt idx)
              obase (* idx C)]
          (dotimes [c C]
            (let [bc (+ obase c)
                  own0 (loop [j 0 acc (aget mueff bc)]
                         (if (< j k)
                           (let [soff (* (aget srcflat (+ so j)) sc)
                                 off (+ aoff (* c k sc) (* j sc))]
                             (recur (inc j)
                                    (loop [q 0 acc acc]
                                      (if (< q sc)
                                        (recur (inc q)
                                               (+ acc (* (aget effalpha (+ off q))
                                                         (aget sim-hf (+ soff q)))))
                                        acc))))
                           acc))
                  gc (aget gcap bc)
                  own0 (if (< own0 0.0) 0.0 own0)
                  own (if (> own0 gc) gc own0)
                  res (if (= nch 0)
                        own
                        (let [cs (loop [j 0 acc 0.0]
                                   (if (< j nch)
                                     (recur (inc j)
                                            (+ acc (aget ratesflat (+ (* (aget chflat (+ co j)) C) c))))
                                     acc))
                              b (* (aget kappaflat bc) cs)
                              v (+ (* (aget widxflat bc) own) (* (aget omwflat bc) b))]
                          (if (< v 0.0) 0.0 (if (> v gc) gc v))))]
              (aset ratesflat bc res))))))
    nil))

;; --- coverage residual-histogram quantiles --------------------------------------------------

(defn hist-bounds-pure!
  "Write calibrated [lo hi] residual log-quantiles for one node/channel into
  `out[0..1]`, matching holon.lattice.model/hist-quantile."
  [^doubles hist ^long off ^double scale ^double total ^long nb
   ^double elo ^double ehi ^double qlo ^double qhi ^doubles out]
  (let [width (/ (- ehi elo) (double nb))]
    (if (<= total 1e-9)
      (do (aset out 0 Double/NaN) (aset out 1 Double/NaN))
      (dotimes [side 2]
        (let [p (if (= side 0) qlo qhi)
              target (* p total)]
          (loop [j 0 acc 0.0]
            (let [cj (* scale (aget hist (+ off j)))
                  acc2 (+ acc cj)]
              (if (or (>= acc2 target) (= j (dec nb)))
                (let [frac (if (> cj 1e-12)
                             (let [x (/ (- target acc) cj)]
                               (if (< x 0.0) 0.0 (if (> x 1.0) 1.0 x)))
                             0.0)]
                  (aset out side (+ elo (* (+ j frac) width))))
                (recur (inc j) acc2)))))))
    nil))

(defn hist-bounds!
  [^doubles hist ^long off ^double scale ^double total ^long nb
   ^double elo ^double ehi ^double qlo ^double qhi ^doubles out]
  (native [^doubles hist ^long off ^double scale ^double total ^long nb
           ^double elo ^double ehi ^double qlo ^double qhi ^doubles out]
    (let [width (/ (- ehi elo) (double nb))]
      (if (<= total 1e-9)
        (do (aset out 0 (/ 0.0 0.0)) (aset out 1 (/ 0.0 0.0)))
        (dotimes [side 2]
          (let [p (if (= side 0) qlo qhi)
                target (* p total)]
            (loop [j 0 acc 0.0]
              (let [cj (* scale (aget hist (+ off j)))
                    acc2 (+ acc cj)]
                (if (or (>= acc2 target) (= j (dec nb)))
                  (let [fr (/ (- target acc) cj)
                        frac (if (> cj 1e-12)
                               (if (< fr 0.0) 0.0 (if (> fr 1.0) 1.0 fr))
                               0.0)]
                    (aset out side (+ elo (* (+ j frac) width))))
                  (recur (inc j) acc2))))))))
    nil))

(defn calibrated-p!
  "Native calibrated exceedance probability for one node/channel; writes
  PAV scratch arrays `sy`/`sw`/`st` (length K)."
  [^doubles caln ^doubles calpos ^double scale ^long off ^doubles edges
   ^double shrink ^long K ^double raw-p ^doubles sy ^doubles sw ^longs st]
  (native [^doubles caln ^doubles calpos ^double scale ^long off ^doubles edges
           ^double shrink ^long K ^double raw-p ^doubles sy ^doubles sw ^longs st]
    (n-calibrated-p caln calpos scale off edges shrink K raw-p sy sw st)))

;; --- fused per-node prediction + projected issued rate (sparse observe) --------------------

(defn predict-issued-node-pure!
  [^doubles lamown ^doubles lam ^doubles lamch ^doubles chsum ^doubles calibpred
   ^doubles mu ^doubles alpha ^doubles ybar ^doubles kappa ^doubles lo ^doubles lc
   ^doubles hflat ^doubles ybarflat ^doubles lamflat ^doubles calibflat
   ^longs src ^longs ch ^longs ip ^doubles dp]
  (let [k (aget ip 0) C (aget ip 1) sc (aget ip 2) nch (aget ip 3) idx (aget ip 4)
        max-growth (aget dp 0) max-branching (aget dp 1)
        ksc (* k sc)]
    ;; own rate (predict-all! own-rate!)
    (dotimes [c C]
      (let [acc0 (aget mu c)
            acc (loop [j 0 acc acc0]
                  (if (< j k)
                    (let [soff (* (aget src j) sc)
                          off (+ (* c ksc) (* j sc))]
                      (recur (inc j)
                             (loop [q 0 acc acc]
                               (if (< q sc)
                                 (recur (inc q)
                                        (+ acc (* (aget alpha (+ off q))
                                                  (aget hflat (+ soff q)))))
                                 acc))))
                    acc))]
        (aset lamown c (if (> acc 0.0) acc 0.0))))
    ;; blend (predict-all! blend!)
    (if (= nch 0)
      (dotimes [c C]
        (aset chsum c 0.0)
        (let [cap (* max-growth (+ 1.0 (aget ybar c)))
              v0 (aget lamown c)
              v (if (> v0 cap) cap v0)
              val (if (< v 0.0) 0.0 v)]
          (aset lam c val)
          (aset lamflat (+ (* idx C) c) val)))
      (dotimes [c C]
        (let [cs (loop [j 0 acc 0.0]
                   (if (< j nch)
                     (recur (inc j)
                            (+ acc (aget lamflat (+ (* (aget ch j) C) c))))
                     acc))
              l1 (aget lo c)
              l2 (aget lc c)
              widx (/ l2 (+ l1 l2 1e-12))
              b (* (aget kappa c) cs)
              v (+ (* widx (aget lamown c)) (* (- 1.0 widx) b))
              cap (* max-growth (+ 1.0 (aget ybar c)))
              val (if (< v 0.0) 0.0 (if (> v cap) cap v))]
          (aset chsum c cs)
          (aset lamch c b)
          (aset lam c val)
          (aset lamflat (+ (* idx C) c) val))))
    ;; projected issued rate (fill-issued!)
    (dotimes [c C]
      (let [total (loop [j 0 acc 0.0]
                    (if (< j k)
                      (let [syoff (* (aget src j) C)
                            off (+ (* c ksc) (* j sc))]
                        (recur (inc j)
                               (loop [q 0 acc acc]
                                 (if (< q sc)
                                   (let [q2 (rem q C)]
                                     (recur (inc q)
                                            (+ acc (* (aget alpha (+ off q))
                                                      (aget ybarflat (+ syoff q2))))))
                                   acc))))
                      acc))
            ybc (aget ybar c)
            share (/ total (if (> ybc 1e-9) ybc 1e-9))
            over? (> share max-branching)
            f (if over? (/ max-branching share) 1.0)
            mu-c (if over?
                   (+ (aget mu c) (* (- share max-branching) ybc))
                   (aget mu c))
            own0 (loop [j 0 acc mu-c]
                   (if (< j k)
                     (let [soff (* (aget src j) sc)
                           off (+ (* c ksc) (* j sc))]
                       (recur (inc j)
                              (loop [q 0 acc acc]
                                (if (< q sc)
                                  (recur (inc q)
                                         (+ acc (* (* f (aget alpha (+ off q)))
                                                   (aget hflat (+ soff q)))))
                                  acc))))
                     acc))
            growth-cap (* max-growth (+ 1.0 ybc))
            own (let [v (if (< own0 0.0) 0.0 own0)]
                  (if (> v growth-cap) growth-cap v))
            res (if (= nch 0)
                  own
                  (let [cs (loop [j 0 acc 0.0]
                             (if (< j nch)
                               (recur (inc j)
                                      (+ acc (aget calibflat (+ (* (aget ch j) C) c))))
                               acc))
                        l1 (aget lo c)
                        l2 (aget lc c)
                        widx (/ l2 (+ l1 l2 1e-12))
                        b (* (aget kappa c) cs)
                        v (+ (* widx own) (* (- 1.0 widx) b))]
                    (if (< v 0.0) 0.0 (if (> v growth-cap) growth-cap v))))]
        (aset calibpred c res)
        (aset calibflat (+ (* idx C) c) res)))
    nil))

(defn predict-issued-node!
  [^doubles lamown ^doubles lam ^doubles lamch ^doubles chsum ^doubles calibpred
   ^doubles mu ^doubles alpha ^doubles ybar ^doubles kappa ^doubles lo ^doubles lc
   ^doubles hflat ^doubles ybarflat ^doubles lamflat ^doubles calibflat
   ^longs src ^longs ch ^longs ip ^doubles dp]
  (native [^doubles lamown ^doubles lam ^doubles lamch ^doubles chsum
           ^doubles calibpred ^doubles mu ^doubles alpha ^doubles ybar
           ^doubles kappa ^doubles lo ^doubles lc ^doubles hflat
           ^doubles ybarflat ^doubles lamflat ^doubles calibflat
           ^longs src ^longs ch ^longs ip ^doubles dp]
    (let [k (aget ip 0) C (aget ip 1) sc (aget ip 2) nch (aget ip 3) idx (aget ip 4)
          max-growth (aget dp 0) max-branching (aget dp 1)
          ksc (* k sc)]
      (dotimes [c C]
        (let [acc0 (aget mu c)
              acc (loop [j 0 acc acc0]
                    (if (< j k)
                      (let [soff (* (aget src j) sc)
                            off (+ (* c ksc) (* j sc))]
                        (recur (inc j)
                               (loop [q 0 acc acc]
                                 (if (< q sc)
                                   (recur (inc q)
                                          (+ acc (* (aget alpha (+ off q))
                                                    (aget hflat (+ soff q)))))
                                   acc))))
                      acc))]
          (aset lamown c (if (> acc 0.0) acc 0.0))))
      (if (= nch 0)
        (dotimes [c C]
          (aset chsum c 0.0)
          (let [cap (* max-growth (+ 1.0 (aget ybar c)))
                v0 (aget lamown c)
                v (if (> v0 cap) cap v0)
                val (if (< v 0.0) 0.0 v)]
            (aset lam c val)
            (aset lamflat (+ (* idx C) c) val)))
        (dotimes [c C]
          (let [cs (loop [j 0 acc 0.0]
                     (if (< j nch)
                       (recur (inc j)
                              (+ acc (aget lamflat (+ (* (aget ch j) C) c))))
                       acc))
                l1 (aget lo c)
                l2 (aget lc c)
                widx (/ l2 (+ l1 l2 1e-12))
                b (* (aget kappa c) cs)
                v (+ (* widx (aget lamown c)) (* (- 1.0 widx) b))
                cap (* max-growth (+ 1.0 (aget ybar c)))
                val (if (< v 0.0) 0.0 (if (> v cap) cap v))]
            (aset chsum c cs)
            (aset lamch c b)
            (aset lam c val)
            (aset lamflat (+ (* idx C) c) val))))
      (dotimes [c C]
        (let [total (loop [j 0 acc 0.0]
                      (if (< j k)
                        (let [syoff (* (aget src j) C)
                              off (+ (* c ksc) (* j sc))]
                          (recur (inc j)
                                 (loop [q 0 acc acc]
                                   (if (< q sc)
                                     (let [q2 (rem q C)]
                                       (recur (inc q)
                                              (+ acc (* (aget alpha (+ off q))
                                                        (aget ybarflat (+ syoff q2))))))
                                     acc))))
                        acc))
              ybc (aget ybar c)
              share (/ total (if (> ybc 1e-9) ybc 1e-9))
              over? (> share max-branching)
              f (if over? (/ max-branching share) 1.0)
              mu-c (if over?
                     (+ (aget mu c) (* (- share max-branching) ybc))
                     (aget mu c))
              own0 (loop [j 0 acc mu-c]
                     (if (< j k)
                       (let [soff (* (aget src j) sc)
                             off (+ (* c ksc) (* j sc))]
                         (recur (inc j)
                                (loop [q 0 acc acc]
                                  (if (< q sc)
                                    (recur (inc q)
                                           (+ acc (* (* f (aget alpha (+ off q)))
                                                     (aget hflat (+ soff q)))))
                                    acc))))
                       acc))
              growth-cap (* max-growth (+ 1.0 ybc))
              own (let [v (if (< own0 0.0) 0.0 own0)]
                    (if (> v growth-cap) growth-cap v))
              res (if (= nch 0)
                    own
                    (let [cs (loop [j 0 acc 0.0]
                               (if (< j nch)
                                 (recur (inc j)
                                        (+ acc (aget calibflat (+ (* (aget ch j) C) c))))
                                 acc))
                          l1 (aget lo c)
                          l2 (aget lc c)
                          widx (/ l2 (+ l1 l2 1e-12))
                          b (* (aget kappa c) cs)
                          v (+ (* widx own) (* (- 1.0 widx) b))]
                      (if (< v 0.0) 0.0 (if (> v growth-cap) growth-cap v))))]
          (aset calibpred c res)
          (aset calibflat (+ (* idx C) c) res))))
    nil))

;; --- calibration exceedance + dispersion updates per node -----------------------------------

(defn calib-disp-node-pure!
  [^doubles y ^doubles lam ^doubles disp ^doubles frac ^doubles caln
   ^doubles calpos ^doubles calscale ^doubles edges ^doubles obsc
   ^longs ip ^doubles dp]
  (let [C (aget ip 0) K (aget ip 1) calib? (= 1 (aget ip 2))
        rho-cal (aget dp 0) dmin (aget dp 1) dmax (aget dp 2)
        rmax (aget dp 3) rmin (aget dp 4)]
    (when calib?
      (dotimes [c C]
        (when (> (aget frac c) 0.5)
          (let [lam-c (aget lam c)
                lam-c (if (> lam-c 0.0) lam-c 0.0)
                phi (aget disp c)
                raw-p (if (<= lam-c 0.0)
                        0.0
                        (let [p (if (> phi (+ 1.0 1e-9))
                                  (let [r (/ lam-c (- phi 1.0))]
                                    (- 1.0 (Math/exp (- (* r (Math/log phi))))))
                                  (- 1.0 (Math/exp (- lam-c))))]
                          (if (> p 1.0) 1.0 (if (< p 0.0) 0.0 p))))
                b (loop [i 0]
                    (if (< i K)
                      (if (<= raw-p (aget edges i)) i (recur (inc i)))
                      (dec K)))
                off (* c K)
                o (if (> (aget y c) 0.0) 1.0 0.0)
                s0 (* rho-cal (aget calscale c))
                [s snew] (if (< s0 1e-100)
                           (do
                             (dotimes [i K]
                               (aset caln (+ off i) (* s0 (aget caln (+ off i))))
                               (aset calpos (+ off i) (* s0 (aget calpos (+ off i)))))
                             (aset calscale c 1.0)
                             [1.0 1.0])
                           (do (aset calscale c s0) [s0 s0]))
                inv (/ 1.0 s)]
            (aset caln (+ off b) (+ (aget caln (+ off b)) inv))
            (aset calpos (+ off b) (+ (aget calpos (+ off b)) (* o inv)))))))
    (dotimes [c C]
      (let [pred0 (aget lam c)
            pred (if (> pred0 0.0) pred0 0.0)
            yv (aget y c)
            dev (- yv pred)
            dep (if (> pred 1e-9)
                  (/ (* dev dev) pred)
                  (if (> yv 0.0) dmax 0.0))
            eta0 (/ 1.0 (+ 10.0 (* 0.25 (aget obsc c))))
            eta (let [x (if (< eta0 rmin) rmin eta0)] (if (> x rmax) rmax x))
            nv (+ (* (- 1.0 eta) (aget disp c)) (* eta dep))
            nv (let [x (if (< nv dmin) dmin nv)] (if (> x dmax) dmax x))]
        (aset disp c nv))))
  nil)

(defn calib-disp-node!
  [^doubles y ^doubles lam ^doubles disp ^doubles frac ^doubles caln
   ^doubles calpos ^doubles calscale ^doubles edges ^doubles obsc
   ^longs ip ^doubles dp]
  (native [^doubles y ^doubles lam ^doubles disp ^doubles frac ^doubles caln
           ^doubles calpos ^doubles calscale ^doubles edges ^doubles obsc
           ^longs ip ^doubles dp]
    (let [C (aget ip 0) K (aget ip 1) calib? (= 1 (aget ip 2))
          rho-cal (aget dp 0) dmin (aget dp 1) dmax (aget dp 2)
          rmax (aget dp 3) rmin (aget dp 4)]
      (when calib?
        (dotimes [c C]
          (when (> (aget frac c) 0.5)
            (let [lam0 (aget lam c)
                  lam-c (if (> lam0 0.0) lam0 0.0)
                  phi (aget disp c)
                  raw-p (if (<= lam-c 0.0)
                          0.0
                          (let [p (if (> phi (+ 1.0 1e-9))
                                    (let [r (/ lam-c (- phi 1.0))]
                                      (- 1.0 (Math/exp (- (* r (Math/log phi))))))
                                    (- 1.0 (Math/exp (- lam-c))))]
                            (if (> p 1.0) 1.0 (if (< p 0.0) 0.0 p))))
                  b (loop [i 0]
                      (if (< i K)
                        (if (<= raw-p (aget edges i)) i (recur (inc i)))
                        (dec K)))
                  off (* c K)
                  o (if (> (aget y c) 0.0) 1.0 0.0)
                  s0 (* rho-cal (aget calscale c))]
              (if (< s0 1e-100)
                (do
                  (dotimes [i K]
                    (aset caln (+ off i) (* s0 (aget caln (+ off i))))
                    (aset calpos (+ off i) (* s0 (aget calpos (+ off i)))))
                  (aset calscale c 1.0)
                  (let [inv 1.0]
                    (aset caln (+ off b) (+ (aget caln (+ off b)) inv))
                    (aset calpos (+ off b) (+ (aget calpos (+ off b)) (* o inv)))))
                (do
                  (aset calscale c s0)
                  (let [inv (/ 1.0 s0)]
                    (aset caln (+ off b) (+ (aget caln (+ off b)) inv))
                    (aset calpos (+ off b) (+ (aget calpos (+ off b)) (* o inv))))))))))
      (dotimes [c C]
        (let [pred0 (aget lam c)
              pred (if (> pred0 0.0) pred0 0.0)
              yv (aget y c)
              dev (- yv pred)
              dep (if (> pred 1e-9)
                    (/ (* dev dev) pred)
                    (if (> yv 0.0) dmax 0.0))
              eta0 (/ 1.0 (+ 10.0 (* 0.25 (aget obsc c))))
              eta (let [x (if (< eta0 rmin) rmin eta0)] (if (> x rmax) rmax x))
              nv (+ (* (- 1.0 eta) (aget disp c)) (* eta dep))
              nv (let [x (if (< nv dmin) dmin nv)] (if (> x dmax) dmax x))]
          (aset disp c nv))))
    nil))
