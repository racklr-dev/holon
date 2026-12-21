(ns holon.lattice.kernels
  "Native regions for the lattice model's hot per-node loops, with pure
  Clojure reference implementations used by equality tests. All kernels
  mutate only the arrays passed in and keep the same operation order as the
  reference loops so results stay bit-exact."
  (:require [jolt.native :refer [native defnative]]))

(set! *unchecked-math* true)

;; --- shared projected-rate / blending helpers ----------------------------------------------

(defn- clip-pure ^double [^double v ^double cap]
  (if (< v 0.0) 0.0 (if (> v cap) cap v)))

(defnative n-clip [v cap]
  (if (< v 0.0) 0.0 (if (> v cap) cap v)))

(defn- own-acc-pure ^double
  [^doubles alpha ^long aoff ^doubles h ^longs src ^long so
   ^long sc ^long k ^long ksc ^long c ^double f ^double mu0]
  (loop [j 0 acc mu0]
    (if (< j k)
      (let [soff (* (long (aget src (+ so j))) sc)
            off (+ aoff (* c ksc) (* j sc))]
        (recur (inc j)
               (loop [q 0 acc acc]
                 (if (< q sc)
                   (recur (inc q)
                          (+ acc (* (* f (aget alpha (+ off q)))
                                    (aget h (+ soff q)))))
                   acc))))
      acc)))

(defnative n-own-acc [alpha aoff h src so sc k ksc c f mu0]
  (loop [j 0 acc mu0]
    (if (< j k)
      (let [soff (* (aget src (+ so j)) sc)
            off (+ aoff (* c ksc) (* j sc))]
        (recur (inc j)
               (loop [q 0 acc acc]
                 (if (< q sc)
                   (recur (inc q)
                          (+ acc (* (* f (aget alpha (+ off q)))
                                    (aget h (+ soff q)))))
                   acc))))
      acc)))

(defn- proj-total-pure ^double
  [^doubles alpha ^long aoff ^longs src ^long so ^doubles ybarflat
   ^long C ^long sc ^long k ^long ksc ^long c]
  (loop [j 0 acc 0.0]
    (if (< j k)
      (let [syoff (* (long (aget src (+ so j))) C)
            off (+ aoff (* c ksc) (* j sc))]
        (recur (inc j)
               (loop [q 0 acc acc]
                 (if (< q sc)
                   (recur (inc q)
                          (+ acc (* (aget alpha (+ off q))
                                    (aget ybarflat (+ syoff (rem q C))))))
                   acc))))
      acc)))

(defnative n-proj-total [alpha aoff src so ybarflat C sc k ksc c]
  (loop [j 0 acc 0.0]
    (if (< j k)
      (let [syoff (* (aget src (+ so j)) C)
            off (+ aoff (* c ksc) (* j sc))]
        (recur (inc j)
               (loop [q 0 acc acc]
                 (if (< q sc)
                   (recur (inc q)
                          (+ acc (* (aget alpha (+ off q))
                                    (aget ybarflat (+ syoff (rem q C))))))
                   acc))))
      acc)))

(defn- branch-share-pure ^double [^double total ^double ybc]
  (/ total (if (> ybc 1e-9) ybc 1e-9)))

(defnative n-branch-share [total ybc]
  (/ total (if (> ybc 1e-9) ybc 1e-9)))

(defn- branch-f-pure ^double [^double share ^double max-branching]
  (if (> share max-branching) (/ max-branching share) 1.0))

(defnative n-branch-f [share max-branching]
  (if (> share max-branching) (/ max-branching share) 1.0))

(defn- branch-mu-pure ^double
  [^double mu ^double share ^double ybc ^double max-branching]
  (if (> share max-branching)
    (+ mu (* (- share max-branching) ybc))
    mu))

(defnative n-branch-mu [mu share ybc max-branching]
  (if (> share max-branching)
    (+ mu (* (- share max-branching) ybc))
    mu))

(defn- blend-widx-pure ^double [^double l1 ^double l2]
  (/ l2 (+ l1 l2 1e-12)))

(defnative n-blend-widx [l1 l2]
  (/ l2 (+ l1 l2 1e-12)))

(defn- blend-v-pure ^double
  [^double widx ^double omw ^double own ^double b ^double cap]
  (clip-pure (+ (* widx own) (* omw b)) cap))

(defnative n-blend-v [widx omw own b cap]
  (n-clip (+ (* widx own) (* omw b)) cap))

(defn- child-sum-pure ^double
  [^doubles flat ^longs ch ^doubles chw ^long choff ^long nch ^long C ^long c]
  (let [weighted? (pos? (alength chw))]
    (loop [j 0 acc 0.0]
      (if (< j nch)
        (let [w (if weighted? (aget chw (+ choff j)) 1.0)]
          (recur (inc j)
                 (+ acc (* w (aget flat (+ (* (long (aget ch (+ choff j))) C) c))))))
        acc))))

(defnative n-child-sum [flat ch chw choff nch C c]
  (let [weighted? (> (alength chw) 0)]
    (loop [j 0 acc 0.0]
      (if (< j nch)
        (let [w (if weighted? (aget chw (+ choff j)) 1.0)]
          (recur (inc j)
                 (+ acc (* w (aget flat (+ (* (aget ch (+ choff j)) C) c))))))
        acc))))

(defn- proj-issued-channel-pure ^double
  [^doubles alpha ^doubles h ^longs src ^doubles ybarflat ^doubles ybar
   ^doubles mu ^doubles kappa ^doubles lo ^doubles lc
   ^doubles childflat ^longs ch ^doubles chw ^long nch
   ^long C ^long sc ^long k ^long c
   ^double max-growth ^double max-branching]
  (let [ksc (* k sc)
        total (proj-total-pure alpha 0 src 0 ybarflat C sc k ksc c)
        ybc (aget ybar c)
        share (branch-share-pure total ybc)
        f (branch-f-pure share max-branching)
        mu-c (branch-mu-pure (aget mu c) share ybc max-branching)
        own0 (own-acc-pure alpha 0 h src 0 sc k ksc c f mu-c)
        growth-cap (* max-growth (+ 1.0 ybc))
        own (clip-pure own0 growth-cap)]
    (if (zero? nch)
      own
      (let [cs (child-sum-pure childflat ch chw 0 nch C c)
            l1 (aget lo c)
            l2 (aget lc c)
            widx (blend-widx-pure l1 l2)
            b (* (aget kappa c) cs)]
        (blend-v-pure widx (- 1.0 widx) own b growth-cap)))))

(defnative n-proj-issued-channel
  [alpha h src ybarflat ybar mu kappa lo lc childflat ch chw nch
   C sc k c max-growth max-branching]
  (let [ksc (* k sc)
        total (n-proj-total alpha 0 src 0 ybarflat C sc k ksc c)
        ybc (aget ybar c)
        share (n-branch-share total ybc)
        f (n-branch-f share max-branching)
        mu-c (n-branch-mu (aget mu c) share ybc max-branching)
        own0 (n-own-acc alpha 0 h src 0 sc k ksc c f mu-c)
        growth-cap (* max-growth (+ 1.0 ybc))
        own (n-clip own0 growth-cap)]
    (if (= nch 0)
      own
      (let [cs (n-child-sum childflat ch chw 0 nch C c)
            l1 (aget lo c)
            l2 (aget lc c)
            widx (n-blend-widx l1 l2)
            b (* (aget kappa c) cs)]
        (n-blend-v widx (- 1.0 widx) own b growth-cap)))))

(defn- proj-issued-batch-channel-pure ^double
  [^doubles alpha ^long aoff ^doubles h ^longs src ^long so
   ^doubles ybarflat ^doubles mu ^doubles kappa ^doubles lo ^doubles lc
   ^doubles childflat ^longs ch ^long choff ^long nch
   ^long C ^long sc ^long k ^long c ^long off ^doubles dpar]
  (let [ksc (* k sc)
        max-growth (aget dpar 0)
        max-branching (aget dpar 1)
        total (proj-total-pure alpha aoff src so ybarflat C sc k ksc c)
        ybc (aget ybarflat (+ off c))
        share (branch-share-pure total ybc)
        f (branch-f-pure share max-branching)
        mu-c (branch-mu-pure (aget mu (+ off c)) share ybc max-branching)
        own0 (own-acc-pure alpha aoff h src so sc k ksc c f mu-c)
        growth-cap (* max-growth (+ 1.0 ybc))
        own (clip-pure own0 growth-cap)]
    (if (zero? nch)
      own
      (let [cs (child-sum-pure childflat ch (double-array 0) choff nch C c)
            l1 (aget lo (+ off c))
            l2 (aget lc (+ off c))
            widx (blend-widx-pure l1 l2)
            b (* (aget kappa (+ off c)) cs)]
        (blend-v-pure widx (- 1.0 widx) own b growth-cap)))))

(defnative n-proj-issued-batch-channel
  [alpha aoff h src so ybarflat mu kappa lo lc childflat ch choff nch
   C sc k c off dpar]
  (let [ksc (* k sc)
        max-growth (aget dpar 0)
        max-branching (aget dpar 1)
        total (n-proj-total alpha aoff src so ybarflat C sc k ksc c)
        ybc (aget ybarflat (+ off c))
        share (n-branch-share total ybc)
        f (n-branch-f share max-branching)
        mu-c (n-branch-mu (aget mu (+ off c)) share ybc max-branching)
        own0 (n-own-acc alpha aoff h src so sc k ksc c f mu-c)
        growth-cap (* max-growth (+ 1.0 ybc))
        own (n-clip own0 growth-cap)]
    (if (= nch 0)
      own
      (let [cs (n-child-sum childflat ch (double-array 0) choff nch C c)
            l1 (aget lo (+ off c))
            l2 (aget lc (+ off c))
            widx (n-blend-widx l1 l2)
            b (* (aget kappa (+ off c)) cs)]
        (n-blend-v widx (- 1.0 widx) own b growth-cap)))))

;; --- own rate (predict-all!) ---------------------------------------------------------------

(defn own-rate-pure!
  [^doubles out ^doubles mu ^doubles alpha ^doubles hflat ^longs src
   ^long k ^long C ^long sc]
  (let [ksc (* k sc)]
    (dotimes [c C]
      (let [acc (own-acc-pure alpha 0 hflat src 0 sc k ksc c 1.0 (aget mu c))]
        (aset out c (if (> acc 0.0) acc 0.0)))))
  nil)

(defn own-rate!
  [^doubles out ^doubles mu ^doubles alpha ^doubles hflat ^longs src
   ^long k ^long C ^long sc]
  (native [^doubles out ^doubles mu ^doubles alpha ^doubles hflat ^longs src
           ^long k ^long C ^long sc]
    (let [ksc (* k sc)]
      (dotimes [c C]
        (let [acc (n-own-acc alpha 0 hflat src 0 sc k ksc c 1.0 (aget mu c))]
          (aset out c (if (> acc 0.0) acc 0.0)))))
    nil))

;; --- blend node (adaptation only; no children reads own) ------------------------------------

(defn blend-pure!
  [^doubles lam ^doubles lam-ch ^doubles chsum ^doubles own ^doubles kappa
   ^doubles lo ^doubles lc ^doubles ybar ^doubles lamflat ^longs ch ^doubles chw
   ^long nch ^long idx ^long C ^double max-growth]
  (if (zero? nch)
    (dotimes [c C]
      (aset chsum c 0.0)
      (let [cap (* max-growth (+ 1.0 (aget ybar c)))
            val (clip-pure (aget own c) cap)]
        (aset lam c val)
        (aset lamflat (+ (* idx C) c) val)))
    (dotimes [c C]
      (let [cs (child-sum-pure lamflat ch chw 0 nch C c)
            l1 (aget lo c)
            l2 (aget lc c)
            widx (blend-widx-pure l1 l2)
            b (* (aget kappa c) cs)
            cap (* max-growth (+ 1.0 (aget ybar c)))
            val (blend-v-pure widx (- 1.0 widx) (aget own c) b cap)]
        (aset chsum c cs)
        (aset lam-ch c b)
        (aset lam c val)
        (aset lamflat (+ (* idx C) c) val))))
  nil)

(defn blend!
  [^doubles lam ^doubles lam-ch ^doubles chsum ^doubles own ^doubles kappa
   ^doubles lo ^doubles lc ^doubles ybar ^doubles lamflat ^longs ch ^doubles chw
   ^long nch ^long idx ^long C ^double max-growth]
  (native [^doubles lam ^doubles lam-ch ^doubles chsum ^doubles own
           ^doubles kappa ^doubles lo ^doubles lc ^doubles ybar ^doubles lamflat
           ^longs ch ^doubles chw ^long nch ^long idx ^long C ^double max-growth]
    (if (= nch 0)
      (dotimes [c C]
        (aset chsum c 0.0)
        (let [cap (* max-growth (+ 1.0 (aget ybar c)))
              val (n-clip (aget own c) cap)]
          (aset lam c val)
          (aset lamflat (+ (* idx C) c) val)))
      (dotimes [c C]
        (let [cs (n-child-sum lamflat ch chw 0 nch C c)
              l1 (aget lo c)
              l2 (aget lc c)
              widx (n-blend-widx l1 l2)
              b (* (aget kappa c) cs)
              cap (* max-growth (+ 1.0 (aget ybar c)))
              val (n-blend-v widx (- 1.0 widx) (aget own c) b cap)]
          (aset chsum c cs)
          (aset lam-ch c b)
          (aset lam c val)
          (aset lamflat (+ (* idx C) c) val))))
    nil))

;; --- projected issued rate (fill-issued!) --------------------------------------------------

(defn fill-issued-pure!
  [^doubles out ^doubles mu ^doubles alpha ^doubles ybar ^doubles kappa
   ^doubles lo ^doubles lc ^doubles hflat ^doubles ybarflat ^doubles calibflat
   ^longs src ^longs ch ^doubles chw ^long nch ^long idx ^long k ^long C ^long sc
   ^doubles dpar]
  (let [max-growth (aget dpar 0)
        max-branching (aget dpar 1)
        base (* (long idx) C)]
    (dotimes [c C]
      (let [res (proj-issued-channel-pure
                 alpha hflat src ybarflat ybar mu kappa lo lc
                 calibflat ch chw nch C sc k c max-growth max-branching)]
        (aset out c res)
        (aset calibflat (+ base c) res))))
  nil)

(defn fill-issued!
  [^doubles out ^doubles mu ^doubles alpha ^doubles ybar ^doubles kappa
   ^doubles lo ^doubles lc ^doubles hflat ^doubles ybarflat ^doubles calibflat
   ^longs src ^longs ch ^doubles chw ^long nch ^long idx ^long k ^long C ^long sc
   ^doubles dpar]
  (native [^doubles out ^doubles mu ^doubles alpha ^doubles ybar ^doubles kappa
           ^doubles lo ^doubles lc ^doubles hflat ^doubles ybarflat ^doubles calibflat
           ^longs src ^longs ch ^doubles chw ^long nch ^long idx ^long k ^long C ^long sc
           ^doubles dpar]
    (let [max-growth (aget dpar 0)
          max-branching (aget dpar 1)
          base (* (long idx) C)]
      (dotimes [c C]
        (let [res (n-proj-issued-channel
                   alpha hflat src ybarflat ybar mu kappa lo lc
                   calibflat ch chw nch C sc k c max-growth max-branching)]
          (aset out c res)
          (aset calibflat (+ base c) res))))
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
                    sb0 (aget ybarflat (+ syoff (rem q C)))
                    sb (if (> sb0 floor) sb0 floor)]
                (aset alpha i
                      (/ (+ (* (aget prior i) yb w) (aget sa i))
                         (+ (* w sb) (aget ta i) l1))))))))))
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
                           (+ (* w sb) (aget ta i) l1))))))))))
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
    (dotimes [c C]
      (let [rc (aget rho-c c)
            rr (aget r c)
            base (* c ksc)]
        (dotimes [j k]
          (let [soff (* (aget src j) sc)
                joff (* j sc)]
            (dotimes [q sc]
              (let [hq (aget hflat (+ soff q))
                    i (+ base joff q)]
                (aset ta i (+ (* rc (aget ta i)) hq))
                (if (not= hq 0.0)
                  (aset sa i (+ (* rc (aget sa i))
                                (* (* rr (aget alpha i)) hq)))
                  (aset sa i (* rc (aget sa i)))))))))))
  (dotimes [c C]
    (let [rc (aget rho-c c)]
      (aset ybar c (+ (* rc (aget ybar c)) (* (- 1.0 rc) (aget y c))))))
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
      (dotimes [c C]
        (let [rc (aget rho-c c)
              rr (aget r c)
              base (* c ksc)]
          (dotimes [j k]
            (let [soff (* (aget src j) sc)
                  joff (* j sc)]
              (dotimes [q sc]
                (let [hq (aget hflat (+ soff q))
                      i (+ base joff q)]
                  (aset ta i (+ (* rc (aget ta i)) hq))
                  (if (not= hq 0.0)
                    (aset sa i (+ (* rc (aget sa i))
                                  (* (* rr (aget alpha i)) hq)))
                    (aset sa i (* rc (aget sa i))))))))))
      (dotimes [c C]
        (let [rc (aget rho-c c)]
          (aset ybar c (+ (* rc (aget ybar c)) (* (- 1.0 rc) (aget y c)))))))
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
   ^longs src ^longs ch ^doubles chw ^long nch ^long idx ^long k ^long C ^long sc
   ^doubles dpar]
  (let [max-growth (aget dpar 0)
        max-branching (aget dpar 1)]
    (dotimes [c C]
      (let [res (proj-issued-channel-pure
                 alpha hflat src ybarflat ybar mu kappa lo lc
                 ratesflat ch chw nch C sc k c max-growth max-branching)]
        (aset ratesflat (+ (* idx C) c) res))))
  nil)

(defn rate-node!
  [^doubles ratesflat ^doubles hflat ^doubles ybarflat ^doubles alpha ^doubles mu
   ^doubles ybar ^doubles kappa ^doubles lo ^doubles lc
   ^longs src ^longs ch ^doubles chw ^long nch ^long idx ^long k ^long C ^long sc
   ^doubles dpar]
  (native [^doubles ratesflat ^doubles hflat ^doubles ybarflat ^doubles alpha
           ^doubles mu ^doubles ybar ^doubles kappa ^doubles lo ^doubles lc
           ^longs src ^longs ch ^doubles chw ^long nch ^long idx ^long k ^long C ^long sc
           ^doubles dpar]
    (let [max-growth (aget dpar 0)
          max-branching (aget dpar 1)]
      (dotimes [c C]
        (let [res (n-proj-issued-channel
                   alpha hflat src ybarflat ybar mu kappa lo lc
                   ratesflat ch chw nch C sc k c max-growth max-branching)]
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
          (let [res (proj-issued-batch-channel-pure
                     alphaflat aoff sim-hf srcflat so ybarflat muflat kappaflat
                     loflat lcflat ratesflat chflat co nch C sc k c obase dpar)]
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
            (let [res (n-proj-issued-batch-channel
                       alphaflat aoff sim-hf srcflat so ybarflat muflat kappaflat
                       loflat lcflat ratesflat chflat co nch C sc k c obase dpar)]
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
  [^doubles ybarflat ^doubles muflat ^doubles loflat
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
                ksc (* k sc)
                total (proj-total-pure
                       alphaflat aoff srcflat so ybarflat C sc k ksc c)
                yb (aget ybarflat bc)
                share (branch-share-pure total yb)
                f (branch-f-pure share max-branching)
                mu-c (branch-mu-pure (aget muflat bc) share yb max-branching)
                l1 (aget loflat bc)
                l2 (aget lcflat bc)
                w (blend-widx-pure l1 l2)]
            (aset mueff bc mu-c)
            (aset gcap bc (* max-growth (+ 1.0 yb)))
            (aset widxflat bc w)
            (aset omwflat bc (- 1.0 w))
            (let [base (+ aoff (* c ksc))]
              (dotimes [q (* k sc)]
                (aset effalpha (+ base q) (* f (aget alphaflat (+ base q)))))))))))
  nil)

(defn rate-step-precompute!
  [^doubles ybarflat ^doubles muflat ^doubles loflat
   ^doubles lcflat ^doubles alphaflat ^longs alphaoff ^longs srcflat
   ^longs srcoff ^longs srccnt ^longs order ^long norder ^longs ip
   ^doubles dpar ^doubles mueff ^doubles gcap ^doubles widxflat
   ^doubles omwflat ^doubles effalpha]
  (native [^doubles ybarflat ^doubles muflat ^doubles loflat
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
                  ksc (* k sc)
                  total (n-proj-total
                         alphaflat aoff srcflat so ybarflat C sc k ksc c)
                  yb (aget ybarflat bc)
                  share (n-branch-share total yb)
                  f (n-branch-f share max-branching)
                  mu-c (n-branch-mu (aget muflat bc) share yb max-branching)
                  l1 (aget loflat bc)
                  l2 (aget lcflat bc)
                  w (n-blend-widx l1 l2)]
              (aset mueff bc mu-c)
              (aset gcap bc (* max-growth (+ 1.0 yb)))
              (aset widxflat bc w)
              (aset omwflat bc (- 1.0 w))
              (let [base (+ aoff (* c ksc))]
                (dotimes [q (* k sc)]
                  (aset effalpha (+ base q) (* f (aget alphaflat (+ base q)))))))))))
    nil))

(defn rate-step-pre-pure!
  [^doubles ratesflat ^doubles sim-hf ^doubles mueff ^doubles gcap
   ^doubles kappaflat ^doubles widxflat ^doubles omwflat ^doubles effalpha ^longs alphaoff
   ^longs srcflat ^longs srcoff ^longs srccnt ^longs chflat ^doubles chwflat ^longs choff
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
                own0 (own-acc-pure effalpha aoff sim-hf srcflat so sc k
                                   (* k sc) c 1.0 (aget mueff bc))
                gc (aget gcap bc)
                own (clip-pure own0 gc)
                res (if (zero? nch)
                      own
                      (let [cs (child-sum-pure ratesflat chflat chwflat co nch C c)
                            b (* (aget kappaflat bc) cs)]
                        (blend-v-pure (aget widxflat bc) (aget omwflat bc)
                                      own b gc)))]
            (aset ratesflat bc res))))))
  nil)

(defn rate-step-pre!
  [^doubles ratesflat ^doubles sim-hf ^doubles mueff ^doubles gcap
   ^doubles kappaflat ^doubles widxflat ^doubles omwflat ^doubles effalpha ^longs alphaoff
   ^longs srcflat ^longs srcoff ^longs srccnt ^longs chflat ^doubles chwflat ^longs choff
   ^longs chcnt ^longs order ^longs ip]
  (native [^doubles ratesflat ^doubles sim-hf ^doubles mueff ^doubles gcap
           ^doubles kappaflat ^doubles widxflat ^doubles omwflat ^doubles effalpha ^longs alphaoff
           ^longs srcflat ^longs srcoff ^longs srccnt ^longs chflat ^doubles chwflat ^longs choff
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
                  own0 (n-own-acc effalpha aoff sim-hf srcflat so sc k
                                  (* k sc) c 1.0 (aget mueff bc))
                  gc (aget gcap bc)
                  own (n-clip own0 gc)
                  res (if (= nch 0)
                        own
                        (let [cs (n-child-sum ratesflat chflat chwflat co nch C c)
                              b (* (aget kappaflat bc) cs)]
                          (n-blend-v (aget widxflat bc) (aget omwflat bc)
                                     own b gc)))]
              (aset ratesflat bc res))))))
    nil))

;; --- posterior-NB flat-buffer simulation (chunk kernel) ------------------------------------

(defn pnb-run-chunk-pure!
  "Pure reference for the flat-buffer posterior-NB chunk simulation. Runs sims
  [from, to) on the packed stable-parameter buffers and accumulates flat
  slot-major totals/paths. Mirrors forecast-posterior-nb's RNG call order and
  floating-point operation order bit-for-bit."
  [^doubles g ^doubles gs ^doubles base-hf ^doubles sim-hf ^doubles stateflat
   ^doubles pflat ^doubles alphaflat ^doubles calnflat ^doubles calposflat
   ^doubles calscale ^doubles auxflat ^doubles factors ^longs lflat
   ^doubles chwflat ^doubles decays ^doubles edges ^doubles totalsflat ^doubles pathsflat
   ^longs ip ^doubles dpar]
  (let [C (aget ip 0) sc (aget ip 1) S (aget ip 2) norder (aget ip 3)
        sims (aget ip 4) horizon (aget ip 5) from (aget ip 6) to (aget ip 7)
        calib? (= 1 (aget ip 8)) uncertain? (= 1 (aget ip 9))
        has-shocks? (= 1 (aget ip 10)) paths? (= 1 (aget ip 11))
        K (aget ip 12) total-src (aget ip 13)
        total-shapes (aget ip 14)
        nslots (* norder C)
        stride (* horizon C)
        li-aoff 0 li-soff norder li-scnt (* 2 norder)
        li-coff (* 3 norder) li-ccnt (* 4 norder)
        li-shoff (* 5 norder) li-boff (* 6 norder)
        li-src (* 7 norder) li-ch (+ (* 7 norder) total-src)
        mu-base 0 kappa-base nslots lo-base (* 2 nslots) lc-base (* 3 nslots)
        ybar-base (* 4 nslots) disp-base (* 5 nslots) frac-base (* 6 nslots)
        shock-sd-base (* 7 nslots)
        level-base nslots shock-base (* 2 nslots)
        bs-base total-shapes
        u (aget dpar 0) max-growth (aget dpar 1) step (aget dpar 2)
        shrink (aget dpar 3) max-branching (aget dpar 4)
        own (double-array C) chsum (double-array C)
        sy (double-array K) sw (double-array K) st (long-array K)
        tot-slot (* sims C) path-slot (* sims stride)]
    (dotimes [ss (- to from)]
      (let [s (+ from ss)]
        (when uncertain?
          (dotimes [slot norder]
            (let [k (aget lflat (+ li-scnt slot))
                  cb (* slot C)
                  sh0 (aget lflat (+ li-shoff slot))
                  bs0 (aget lflat (+ li-boff slot))
                  len (+ C (* C k))]
              (dotimes [i len]
                (let [a (aget auxflat (+ sh0 i))]
                  (aset factors (+ sh0 i)
                        (if (< a 1e-9) 1.0
                            (rng-gamma-pure! g a (/ 1.0 a))))))
              (dotimes [c C]
                (let [n (loop [j 0 acc 0.0]
                          (if (< j k)
                            (recur (inc j)
                                   (+ acc (* (aget factors (+ sh0 C (* c k) j))
                                             (aget auxflat (+ bs-base bs0 (* c k) j)))))
                            acc))]
                  (when (> n max-branching)
                    (let [scale (/ max-branching n)
                          muv (aget pflat (+ mu-base cb c))
                          den (if (> muv 1e-12) muv 1e-12)]
                      (dotimes [j k]
                        (let [idx (+ sh0 C (* c k) j)]
                          (aset factors idx (* scale (aget factors idx)))))
                      (let [fidx (+ sh0 c)]
                        (aset factors fidx
                              (+ (aget factors fidx)
                                 (/ (* (- n max-branching)
                                       (aget pflat (+ ybar-base cb c)))
                                    den)))))))))))
        (dotimes [slot norder]
          (let [cb (* slot C) hb (* slot sc)]
            (dotimes [c C] (aset stateflat (+ level-base cb c) 0.0))
            (dotimes [q sc] (aset sim-hf (+ hb q) (aget base-hf (+ hb q))))))
        (when has-shocks?
          (dotimes [slot norder]
            (let [cb (* slot C)]
              (dotimes [c C]
                (let [idx (+ cb c)
                      sd (aget pflat (+ shock-sd-base idx))]
                  (aset stateflat (+ shock-base idx)
                        (if (> sd 0.0)
                          (Math/exp (- (* sd (rng-normal-pure! gs))
                                       (* 0.5 sd sd)))
                          1.0)))))))
        (dotimes [t horizon]
          (let [half-var (* 0.5 step step (inc t))]
            (dotimes [slot norder]
              (let [k (aget lflat (+ li-scnt slot))
                    aoff (aget lflat (+ li-aoff slot))
                    so (aget lflat (+ li-soff slot))
                    co (aget lflat (+ li-coff slot))
                    nch (aget lflat (+ li-ccnt slot))
                    cb (* slot C)
                    ksc (* k sc)
                    sh0 (aget lflat (+ li-shoff slot))]
                (if uncertain?
                  (do
                    (dotimes [c C]
                      (aset own c (* (aget pflat (+ mu-base cb c))
                                     (aget factors (+ sh0 c)))))
                    (dotimes [j k]
                      (let [sr (aget lflat (+ li-src so j))
                            hb (* sr sc)]
                        (dotimes [c C]
                          (let [dot (loop [q 0 acc 0.0]
                                      (if (< q sc)
                                        (recur (inc q)
                                               (+ acc (* (aget alphaflat
                                                               (+ aoff (* c ksc) (* j sc) q))
                                                         (aget sim-hf (+ hb q)))))
                                        acc))]
                            (aset own c
                                  (+ (aget own c)
                                     (* (aget factors (+ sh0 C (* c k) j))
                                        dot))))))))
                  (do
                    (dotimes [c C]
                      (aset own c (aget pflat (+ mu-base cb c))))
                    (dotimes [j k]
                      (let [sr (aget lflat (+ li-src so j))
                            hb (* sr sc)]
                        (dotimes [c C]
                          (let [dot (loop [q 0 acc 0.0]
                                      (if (< q sc)
                                        (recur (inc q)
                                               (+ acc (* (aget alphaflat
                                                               (+ aoff (* c ksc) (* j sc) q))
                                                         (aget sim-hf (+ hb q)))))
                                        acc))]
                            (aset own c (+ (aget own c) dot))))))))
                (when has-shocks?
                  (dotimes [c C]
                    (aset own c (* (aget own c)
                                   (aget stateflat (+ shock-base cb c))))))
                (when (pos? nch)
                  (dotimes [c C] (aset chsum c 0.0))
                  (dotimes [j nch]
                    (let [cs (aget lflat (+ li-ch co j))
                          cb2 (* cs C)
                          w (aget chwflat (+ co j))]
                      (dotimes [c C]
                        (aset chsum c (+ (aget chsum c)
                                         (* w (aget stateflat (+ cb2 c)))))))))
                (when (> step 0.0)
                  (dotimes [c C]
                    (aset stateflat (+ level-base cb c)
                          (+ (aget stateflat (+ level-base cb c))
                             (* step (rng-normal-pure! g))))))
                (dotimes [c C]
                  (let [ix (+ cb c)
                        lv (aget stateflat (+ level-base ix))
                        yb (aget pflat (+ ybar-base ix))
                        own0 (aget own c)
                        own-pos (if (> own0 0.0) own0 0.0)
                        cap (* max-growth (+ 1.0 yb))
                        rpart (* own-pos (Math/exp (- lv half-var)))
                        rate (if (< rpart cap) rpart cap)
                        disp (aget pflat (+ disp-base ix))
                        frac (aget pflat (+ frac-base ix))
                        d (if (< frac 0.5)
                            (* u (rng-neg-binomial-pure!
                                  g (/ rate u)
                                  (/ (if (> disp u) disp u) u)))
                            (let [phi0 (/ (if (> disp u) disp u) u)
                                  phi (if (> phi0 1.0) phi0 1.0)
                                  raw-p (raw-p-pure rate phi)
                                  q0 (if calib?
                                       (calibrated-p-pure
                                        calnflat calposflat (aget calscale ix)
                                        (* ix K) edges shrink K raw-p sy sw st)
                                       raw-p)
                                  q (if (< q0 1e-6) 1e-6
                                        (if (> q0 0.999999) 0.999999 q0))
                                  ur (rng-next-pure! g)]
                              (if (> ur q)
                                0.0
                                (if (<= rate 0.0)
                                  0.0
                                  (let [mean-p (/ rate q)
                                        var-p0 (- (/ (* phi rate) q)
                                                  (* rate rate (/ (- 1.0 q) (* q q))))
                                        vmin (* 1e-8 mean-p mean-p)
                                        var-p (if (> var-p0 vmin) var-p0 vmin)]
                                    (if (< var-p (* 1e-12 mean-p mean-p))
                                      mean-p
                                      (let [shape (/ (* mean-p mean-p) var-p)
                                            scale (/ var-p mean-p)
                                            gv (rng-gamma-pure! g shape scale)]
                                        (if (> gv 0.0) gv 0.0))))))))]
                    (aset stateflat ix
                          (if (= nch 0)
                            d
                            (let [l1 (aget pflat (+ lo-base ix))
                                  l2 (aget pflat (+ lc-base ix))
                                  w (/ l2 (+ l1 l2 1e-12))
                                  omw (- 1.0 w)
                                  kp (aget pflat (+ kappa-base ix))]
                              (+ (* w d) (* (* omw kp) (aget chsum c))))))))))
            (dotimes [slot norder]
              (let [cb (* slot C)
                    hb (* slot sc)
                    tb (* slot tot-slot)
                    pb (* slot path-slot)]
                (dotimes [c C]
                  (let [yi (aget stateflat (+ cb c))
                        ti (+ tb (* s C) c)]
                    (aset totalsflat ti (+ (aget totalsflat ti) yi))
                    (when paths?
                      (aset pathsflat (+ pb (* s stride) (* t C) c) yi))))
                (dotimes [si S]
                  (let [d (aget decays si)
                        off (* si C)]
                    (dotimes [c C]
                      (let [hi (+ hb off c)]
                        (aset sim-hf hi
                              (+ (* d (aget sim-hf hi))
                                 (* (- 1.0 d) (aget stateflat (+ cb c))))))))))))))))
  nil)

(defnative n-pnb-own-drawn!
  [own pflat alphaflat factors sim-hf lflat li-src so aoff sh0 mu-base cb k C sc ksc]
  (dotimes [c C]
    (aset own c (* (aget pflat (+ mu-base cb c))
                   (aget factors (+ sh0 c)))))
  (dotimes [j k]
    (let [sr (aget lflat (+ li-src so j))
          hb (* sr sc)]
      (dotimes [c C]
        (let [dot (loop [q 0 acc 0.0]
                    (if (< q sc)
                      (recur (inc q)
                             (+ acc (* (aget alphaflat (+ aoff (* c ksc) (* j sc) q))
                                       (aget sim-hf (+ hb q)))))
                      acc))]
          (aset own c
                (+ (aget own c)
                   (* (aget factors (+ sh0 C (* c k) j)) dot)))))))
  nil)

(defnative n-pnb-factors-slot!
  [g factors auxflat pflat lflat slot C norder max-branching total-shapes]
  (let [li-scnt (* 2 norder)
        li-shoff (* 5 norder)
        li-boff (* 6 norder)
        nslots (* norder C)
        mu-base 0
        ybar-base (* 4 nslots)
        k (aget lflat (+ li-scnt slot))
        cb (* slot C)
        sh0 (aget lflat (+ li-shoff slot))
        bs0 (aget lflat (+ li-boff slot))
        len (+ C (* C k))]
    (dotimes [i len]
      (let [a (aget auxflat (+ sh0 i))]
        (aset factors (+ sh0 i)
              (if (< a 1e-9) 1.0 (n-gamma! g a (/ 1.0 a))))))
    (dotimes [c C]
      (let [n (loop [j 0 acc 0.0]
                (if (< j k)
                  (recur (inc j)
                         (+ acc (* (aget factors (+ sh0 C (* c k) j))
                                   (aget auxflat (+ total-shapes bs0 (* c k) j)))))
                  acc))]
        (when (> n max-branching)
          (let [scale (/ max-branching n)
                muv (aget pflat (+ mu-base cb c))
                den (if (> muv 1e-12) muv 1e-12)]
            (dotimes [j k]
              (let [idx (+ sh0 C (* c k) j)]
                (aset factors idx (* scale (aget factors idx)))))
            (let [fidx (+ sh0 c)]
              (aset factors fidx
                    (+ (aget factors fidx)
                       (/ (* (- n max-branching)
                             (aget pflat (+ ybar-base cb c)))
                          den)))))))))
  nil)

(defn pnb-run-chunk!
  [^doubles g ^doubles gs ^doubles base-hf ^doubles sim-hf ^doubles stateflat
   ^doubles pflat ^doubles alphaflat ^doubles calnflat ^doubles calposflat
   ^doubles calscale ^doubles auxflat ^doubles factors ^longs lflat
   ^doubles chwflat ^doubles decays ^doubles edges ^doubles totalsflat ^doubles pathsflat
   ^longs ip ^doubles dpar]
  (native [^doubles g ^doubles gs ^doubles base-hf ^doubles sim-hf
           ^doubles stateflat ^doubles pflat ^doubles alphaflat
           ^doubles calnflat ^doubles calposflat ^doubles calscale
           ^doubles auxflat ^doubles factors ^longs lflat ^doubles chwflat ^doubles decays
           ^doubles edges ^doubles totalsflat ^doubles pathsflat ^longs ip
           ^doubles dpar]
    (let [C (aget ip 0) sc (aget ip 1) S (aget ip 2) norder (aget ip 3)
          sims (aget ip 4) horizon (aget ip 5) from (aget ip 6) to (aget ip 7)
          calib? (= 1 (aget ip 8)) uncertain? (= 1 (aget ip 9))
          has-shocks? (= 1 (aget ip 10)) paths? (= 1 (aget ip 11))
          K (aget ip 12) total-src (aget ip 13)
          total-shapes (aget ip 14)
          nslots (* norder C)
          stride (* horizon C)
          li-aoff 0 li-soff norder li-scnt (* 2 norder)
          li-coff (* 3 norder) li-ccnt (* 4 norder)
          li-shoff (* 5 norder)
          li-src (* 7 norder) li-ch (+ (* 7 norder) total-src)
          mu-base 0 kappa-base nslots lo-base (* 2 nslots) lc-base (* 3 nslots)
          ybar-base (* 4 nslots) disp-base (* 5 nslots) frac-base (* 6 nslots)
          shock-sd-base (* 7 nslots)
          level-base nslots shock-base (* 2 nslots)
          u (aget dpar 0) max-growth (aget dpar 1) step (aget dpar 2)
          shrink (aget dpar 3) max-branching (aget dpar 4)
          own (double-array C) chsum (double-array C)
          sy (double-array K) sw (double-array K) st (long-array K)
          tot-slot (* sims C) path-slot (* sims stride)]
      (dotimes [ss (- to from)]
        (let [s (+ from ss)]
          (when uncertain?
            (dotimes [slot norder]
              (n-pnb-factors-slot! g factors auxflat pflat lflat slot C
                                   norder max-branching total-shapes)))
          (dotimes [slot norder]
            (let [cb (* slot C) hb (* slot sc)]
              (dotimes [c C] (aset stateflat (+ level-base cb c) 0.0))
              (dotimes [q sc] (aset sim-hf (+ hb q) (aget base-hf (+ hb q))))))
          (when has-shocks?
            (dotimes [slot norder]
              (let [cb (* slot C)]
                (dotimes [c C]
                  (let [idx (+ cb c)
                        sd (aget pflat (+ shock-sd-base idx))]
                    (aset stateflat (+ shock-base idx)
                          (if (> sd 0.0)
                            (Math/exp (- (* sd (n-normal! gs))
                                         (* 0.5 sd sd)))
                            1.0)))))))
          (dotimes [t horizon]
            (let [half-var (* 0.5 step step (inc t))]
              (dotimes [slot norder]
                (let [k (aget lflat (+ li-scnt slot))
                      aoff (aget lflat (+ li-aoff slot))
                      so (aget lflat (+ li-soff slot))
                      co (aget lflat (+ li-coff slot))
                      nch (aget lflat (+ li-ccnt slot))
                      cb (* slot C)
                      ksc (* k sc)
                      sh0 (aget lflat (+ li-shoff slot))]
                  (if uncertain?
                    (n-pnb-own-drawn! own pflat alphaflat factors sim-hf lflat
                                      li-src so aoff sh0 mu-base cb k C sc ksc)
                    (do
                      (dotimes [c C]
                        (aset own c (aget pflat (+ mu-base cb c))))
                      (dotimes [j k]
                        (let [sr (aget lflat (+ li-src so j))
                              hb (* sr sc)]
                          (dotimes [c C]
                            (let [dot (loop [q 0 acc 0.0]
                                        (if (< q sc)
                                          (recur (inc q)
                                                 (+ acc (* (aget alphaflat
                                                                 (+ aoff (* c ksc) (* j sc) q))
                                                           (aget sim-hf (+ hb q)))))
                                          acc))]
                              (aset own c (+ (aget own c) dot))))))))
                  (when has-shocks?
                    (dotimes [c C]
                      (aset own c (* (aget own c)
                                     (aget stateflat (+ shock-base cb c))))))
                  (when (> nch 0)
                    (dotimes [c C] (aset chsum c 0.0))
                    (dotimes [j nch]
                      (let [cs (aget lflat (+ li-ch co j))
                            cb2 (* cs C)
                            w (aget chwflat (+ co j))]
                        (dotimes [c C]
                          (aset chsum c (+ (aget chsum c)
                                           (* w (aget stateflat (+ cb2 c)))))))))
                  (when (> step 0.0)
                    (dotimes [c C]
                      (aset stateflat (+ level-base cb c)
                            (+ (aget stateflat (+ level-base cb c))
                               (* step (n-normal! g))))))
                  (dotimes [c C]
                    (let [ix (+ cb c)
                          lv (aget stateflat (+ level-base ix))
                          yb (aget pflat (+ ybar-base ix))
                          own0 (aget own c)
                          own-pos (if (> own0 0.0) own0 0.0)
                          cap (* max-growth (+ 1.0 yb))
                          rpart (* own-pos (Math/exp (- lv half-var)))
                          rate (if (< rpart cap) rpart cap)
                          disp (aget pflat (+ disp-base ix))
                          frac (aget pflat (+ frac-base ix))
                          du (if (> disp u) disp u)
                          d (if (< frac 0.5)
                              (* u (n-neg-binomial! g (/ rate u) (/ du u)))
                              (let [phi0 (/ du u)
                                    phi (if (> phi0 1.0) phi0 1.0)
                                    raw-p (if (<= rate 0.0)
                                            0.0
                                            (let [p (if (> phi (+ 1.0 1e-9))
                                                      (let [r (/ rate (- phi 1.0))]
                                                        (- 1.0 (Math/exp (- (* r (Math/log phi))))))
                                                      (- 1.0 (Math/exp (- rate))))]
                                              (if (> p 1.0) 1.0
                                                  (if (< p 0.0) 0.0 p))))
                                    q0 (if calib?
                                         (n-calibrated-p
                                          calnflat calposflat (aget calscale ix)
                                          (* ix K) edges shrink K raw-p sy sw st)
                                         raw-p)
                                    q (if (< q0 1e-6) 1e-6
                                          (if (> q0 0.999999) 0.999999 q0))
                                    ur (n-next! g)]
                                (if (> ur q)
                                  0.0
                                  (if (<= rate 0.0)
                                    0.0
                                    (let [mean-p (/ rate q)
                                          var-p0 (- (/ (* phi rate) q)
                                                    (* rate rate (/ (- 1.0 q) (* q q))))
                                          vmin (* 1e-8 mean-p mean-p)
                                          var-p (if (> var-p0 vmin) var-p0 vmin)]
                                      (if (< var-p (* 1e-12 mean-p mean-p))
                                        mean-p
                                        (let [shape (/ (* mean-p mean-p) var-p)
                                              scale (/ var-p mean-p)
                                              gv (n-gamma! g shape scale)]
                                          (if (> gv 0.0) gv 0.0))))))))]
                      (aset stateflat ix
                            (if (= nch 0)
                              d
                              (let [l1 (aget pflat (+ lo-base ix))
                                    l2 (aget pflat (+ lc-base ix))
                                    w (/ l2 (+ l1 l2 1e-12))
                                    omw (- 1.0 w)
                                    kp (aget pflat (+ kappa-base ix))]
                                (+ (* w d) (* (* omw kp) (aget chsum c))))))))))
              (dotimes [slot norder]
                (let [cb (* slot C)
                      hb (* slot sc)
                      tb (* slot tot-slot)
                      pb (* slot path-slot)]
                  (dotimes [c C]
                    (let [yi (aget stateflat (+ cb c))
                          ti (+ tb (* s C) c)]
                      (aset totalsflat ti (+ (aget totalsflat ti) yi))
                      (when paths?
                        (aset pathsflat (+ pb (* s stride) (* t C) c) yi))))
                  (dotimes [si S]
                    (let [d (aget decays si)
                          off (* si C)]
                      (dotimes [c C]
                        (let [hi (+ hb off c)]
                          (aset sim-hf hi
                                (+ (* d (aget sim-hf hi))
                                   (* (- 1.0 d) (aget stateflat (+ cb c))))))))))))))))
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
   ^longs src ^longs ch ^doubles chw ^longs ip ^doubles dp]
  (let [k (aget ip 0) C (aget ip 1) sc (aget ip 2) nch (aget ip 3) idx (aget ip 4)
        max-growth (aget dp 0) max-branching (aget dp 1)
        ksc (* k sc)]
    ;; own rate (predict-all! own-rate!)
    (dotimes [c C]
      (let [acc (own-acc-pure alpha 0 hflat src 0 sc k ksc c 1.0 (aget mu c))]
        (aset lamown c (if (> acc 0.0) acc 0.0))))
    ;; blend (predict-all! blend!)
    (if (zero? nch)
      (dotimes [c C]
        (aset chsum c 0.0)
        (let [cap (* max-growth (+ 1.0 (aget ybar c)))
              val (clip-pure (aget lamown c) cap)]
          (aset lam c val)
          (aset lamflat (+ (* idx C) c) val)))
      (dotimes [c C]
        (let [cs (child-sum-pure lamflat ch chw 0 nch C c)
              l1 (aget lo c)
              l2 (aget lc c)
              widx (blend-widx-pure l1 l2)
              b (* (aget kappa c) cs)
              cap (* max-growth (+ 1.0 (aget ybar c)))
              val (blend-v-pure widx (- 1.0 widx) (aget lamown c) b cap)]
          (aset chsum c cs)
          (aset lamch c b)
          (aset lam c val)
          (aset lamflat (+ (* idx C) c) val))))
    ;; projected issued rate (fill-issued!)
    (dotimes [c C]
      (let [res (proj-issued-channel-pure
                 alpha hflat src ybarflat ybar mu kappa lo lc
                 calibflat ch chw nch C sc k c max-growth max-branching)]
        (aset calibpred c res)
        (aset calibflat (+ (* idx C) c) res)))
    nil))

(defn predict-issued-node!
  [^doubles lamown ^doubles lam ^doubles lamch ^doubles chsum ^doubles calibpred
   ^doubles mu ^doubles alpha ^doubles ybar ^doubles kappa ^doubles lo ^doubles lc
   ^doubles hflat ^doubles ybarflat ^doubles lamflat ^doubles calibflat
   ^longs src ^longs ch ^doubles chw ^longs ip ^doubles dp]
  (native [^doubles lamown ^doubles lam ^doubles lamch ^doubles chsum
           ^doubles calibpred ^doubles mu ^doubles alpha ^doubles ybar
           ^doubles kappa ^doubles lo ^doubles lc ^doubles hflat
           ^doubles ybarflat ^doubles lamflat ^doubles calibflat
           ^longs src ^longs ch ^doubles chw ^longs ip ^doubles dp]
    (let [k (aget ip 0) C (aget ip 1) sc (aget ip 2) nch (aget ip 3) idx (aget ip 4)
          max-growth (aget dp 0) max-branching (aget dp 1)
          ksc (* k sc)]
      (dotimes [c C]
        (let [acc (n-own-acc alpha 0 hflat src 0 sc k ksc c 1.0 (aget mu c))]
          (aset lamown c (if (> acc 0.0) acc 0.0))))
      (if (= nch 0)
        (dotimes [c C]
          (aset chsum c 0.0)
          (let [cap (* max-growth (+ 1.0 (aget ybar c)))
                val (n-clip (aget lamown c) cap)]
            (aset lam c val)
            (aset lamflat (+ (* idx C) c) val)))
        (dotimes [c C]
          (let [cs (n-child-sum lamflat ch chw 0 nch C c)
                l1 (aget lo c)
                l2 (aget lc c)
                widx (n-blend-widx l1 l2)
                b (* (aget kappa c) cs)
                cap (* max-growth (+ 1.0 (aget ybar c)))
                val (n-blend-v widx (- 1.0 widx) (aget lamown c) b cap)]
            (aset chsum c cs)
            (aset lamch c b)
            (aset lam c val)
            (aset lamflat (+ (* idx C) c) val))))
      (dotimes [c C]
        (let [res (n-proj-issued-channel
                   alpha hflat src ybarflat ybar mu kappa lo lc
                   calibflat ch chw nch C sc k c max-growth max-branching)]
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
        rmax (aget dp 3) rmin (aget dp 4)
        u (if (> (alength dp) 5) (aget dp 5) 1.0)]
    (when calib?
      (dotimes [c C]
        (when (> (aget frac c) 0.5)
          (let [lam-c (aget lam c)
                lam-c (if (> lam-c 0.0) lam-c 0.0)
                phi (/ (aget disp c) u)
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
                s (if (< s0 1e-100)
                    (do
                      (dotimes [i K]
                        (aset caln (+ off i) (* s0 (aget caln (+ off i))))
                        (aset calpos (+ off i) (* s0 (aget calpos (+ off i)))))
                      (aset calscale c 1.0)
                      1.0)
                    (do (aset calscale c s0) s0))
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
                  (if (> yv 0.0) (* dmax u) 0.0))
            eta0 (/ 1.0 (+ 10.0 (* 0.25 (aget obsc c))))
            eta (let [x (if (< eta0 rmin) rmin eta0)] (if (> x rmax) rmax x))
            nv (+ (* (- 1.0 eta) (/ (aget disp c) u)) (* eta (/ dep u)))
            nv (let [x (if (< nv dmin) dmin nv)] (if (> x dmax) dmax x))]
        (aset disp c (* u nv)))))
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
          rmax (aget dp 3) rmin (aget dp 4)
          u (if (> (alength dp) 5) (aget dp 5) 1.0)]
      (when calib?
        (dotimes [c C]
          (when (> (aget frac c) 0.5)
            (let [lam0 (aget lam c)
                  lam-c (if (> lam0 0.0) lam0 0.0)
                  phi (/ (aget disp c) u)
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
                    (if (> yv 0.0) (* dmax u) 0.0))
              eta0 (/ 1.0 (+ 10.0 (* 0.25 (aget obsc c))))
              eta (let [x (if (< eta0 rmin) rmin eta0)] (if (> x rmax) rmax x))
              nv (+ (* (- 1.0 eta) (/ (aget disp c) u)) (* eta (/ dep u)))
              nv (let [x (if (< nv dmin) dmin nv)] (if (> x dmax) dmax x))]
          (aset disp c (* u nv)))))
    nil))

(defn calib-table-node-pure!
  "Exceedance-table portion of calib-disp-node-pure! without the adaptive
  dispersion update; used by constant-rate observe! paths where that update
  would be overwritten."
  [^doubles y ^doubles lam ^doubles disp ^doubles frac ^doubles caln
   ^doubles calpos ^doubles calscale ^doubles edges
   ^longs ip ^doubles dp]
  (let [C (aget ip 0) K (aget ip 1) calib? (= 1 (aget ip 2))
        rho-cal (aget dp 0)
        u (if (> (alength dp) 5) (aget dp 5) 1.0)]
    (when calib?
      (dotimes [c C]
        (when (> (aget frac c) 0.5)
          (let [lam-c (aget lam c)
                lam-c (if (> lam-c 0.0) lam-c 0.0)
                phi (/ (aget disp c) u)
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
                s (if (< s0 1e-100)
                    (do
                      (dotimes [i K]
                        (aset caln (+ off i) (* s0 (aget caln (+ off i))))
                        (aset calpos (+ off i) (* s0 (aget calpos (+ off i)))))
                      (aset calscale c 1.0)
                      1.0)
                    (do (aset calscale c s0) s0))
                inv (/ 1.0 s)]
            (aset caln (+ off b) (+ (aget caln (+ off b)) inv))
            (aset calpos (+ off b) (+ (aget calpos (+ off b)) (* o inv)))))))
    nil))

(defn calib-table-node!
  [^doubles y ^doubles lam ^doubles disp ^doubles frac ^doubles caln
   ^doubles calpos ^doubles calscale ^doubles edges
   ^longs ip ^doubles dp]
  (native [^doubles y ^doubles lam ^doubles disp ^doubles frac ^doubles caln
           ^doubles calpos ^doubles calscale ^doubles edges
           ^longs ip ^doubles dp]
    (let [C (aget ip 0) K (aget ip 1) calib? (= 1 (aget ip 2))
          rho-cal (aget dp 0)
          u (if (> (alength dp) 5) (aget dp 5) 1.0)]
      (when calib?
        (dotimes [c C]
          (when (> (aget frac c) 0.5)
            (let [lam0 (aget lam c)
                  lam-c (if (> lam0 0.0) lam0 0.0)
                  phi (/ (aget disp c) u)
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
    nil))
)
