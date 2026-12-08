/*
 * Bessel functions of real order and real argument for TSFC kernels.
 *
 *   tsfc_cyl_bessel_j(v, x)  Bessel function of the first kind, J_v(x)
 *   tsfc_cyl_bessel_y(v, x)  Bessel function of the second kind, Y_v(x)
 *   tsfc_cyl_bessel_i(v, x)  Modified Bessel function of the first kind, I_v(x)
 *   tsfc_cyl_bessel_k(v, x)  Modified Bessel function of the second kind, K_v(x)
 *
 * The C library only provides J and Y of integer order, so TSFC adds this
 * file as a preamble to kernels that need the other cases.
 *
 * Provenance: ported to C from the Cephes routines in scipy/xsf
 * (https://github.com/scipy/xsf, commit
 * 7dc5c4fe46521a329a9eb5a045eaa383931d8afe), files
 * include/xsf/cephes/{jv,yv,airy,polevl,scipy_iv,trig}.h. The C++ was
 * translated back to C and the error reporting (set_error) was dropped.
 * The other changes are:
 *   - j0, j1 and yn come from the C library, and Gamma, log|Gamma| and
 *     1/Gamma are computed with tgamma and lgamma from the C library.
 *   - airy computes the phase zeta + pi/4 in double precision, as the
 *     original Cephes code does, instead of in double-double arithmetic.
 *   - tsfc_cyl_bessel_k uses the Temme method of scipy_iv.h (ikv_temme),
 *     which computes K_v together with I_v.
 *   - tsfc_cyl_bessel_y uses the reflection formula of yv.h only for
 *     0 < v < 2. For larger v it recurs forward in the order, and for v < 0
 *     it uses DLMF 10.4.2, because the reflection formula needs J of large
 *     negative order, which is inaccurate.
 *   - tsfc_cyl_bessel_j keeps the sign for a negative integer order and a
 *     tiny argument, and falls back to the power series when the backward
 *     recurrence overflows.
 *   - The table of the uniform asymptotic expansion stores only the nonzero
 *     coefficients.
 * In xsf itself (xsf/cpu/bessel.h), J, Y and K of real argument are computed
 * with AMOS, and the Cephes routines above are its fallbacks.
 *
 * License: the xsf code is distributed under the BSD 3-Clause License,
 * reproduced below together with the notices of the code it bundles.
 *
 * ---------------------------------------------------------------------------
 * BSD 3-Clause License
 *
 * Copyright (c) 2024, SciPy
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *    this list of conditions and the following disclaimer in the documentation
 *    and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 *    contributors may be used to endorse or promote products derived from
 *    this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 * ---------------------------------------------------------------------------
 * Cephes Math Library Release 2.8:  June, 2000
 * Copyright 1984, 1987, 1988, 1989, 1992, 2000 by Stephen L. Moshier
 *
 * Distributed under the 3-clause BSD license with permission from the author,
 * see https://lists.debian.org/debian-legal/2004/12/msg00295.html
 * ---------------------------------------------------------------------------
 * The Temme method (temme_ik_series, CF1_ik, CF2_ik, ikv_temme) originates
 * from the Boost C++ library, boost/math/special_functions/detail/bessel_ik.hpp:
 *
 *     Copyright (c) 2006 Xiaogang Zhang
 *     Use, modification and distribution are subject to the
 *     Boost Software License, Version 1.0.
 *
 *     Boost Software License - Version 1.0 - August 17th, 2003
 *
 *     Permission is hereby granted, free of charge, to any person or
 *     organization obtaining a copy of the software and accompanying
 *     documentation covered by this license (the "Software") to use, reproduce,
 *     display, distribute, execute, and transmit the Software, and to prepare
 *     derivative works of the Software, and to permit third-parties to whom the
 *     Software is furnished to do so, all subject to the following:
 *
 *     The copyright notices in the Software and this entire statement,
 *     including the above license grant, this restriction and the following
 *     disclaimer, must be included in all copies of the Software, in whole or
 *     in part, and all derivative works of the Software, unless such copies or
 *     derivative works are solely in the form of machine-executable object code
 *     generated by a source language processor.
 *
 *     THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
 *     OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 *     MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, TITLE AND
 *     NON-INFRINGEMENT. IN NO EVENT SHALL THE COPYRIGHT HOLDERS OR ANYONE
 *     DISTRIBUTING THE SOFTWARE BE LIABLE FOR ANY DAMAGES OR OTHER LIABILITY,
 *     WHETHER IN CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
 *     CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 *     SOFTWARE.
 *
 * The rest of scipy_iv.h is Copyright (C) 2009 Pauli Virtanen, distributed
 * under the same license as SciPy.
 * ---------------------------------------------------------------------------
 */

#include <math.h>
#include <stddef.h>

#define TSFC_BESSEL_MACHEP 1.1102230246251565404236316680908203125E-16
#define TSFC_BESSEL_MAXLOG 7.097827128933839730962063185871E2
#define TSFC_BESSEL_MAXGAM 171.624376956302725
#define TSFC_BESSEL_MAXITER 500
#define TSFC_BESSEL_PI 3.14159265358979323846264338327950288
#define TSFC_BESSEL_EULER 0.577215664901532860606512090082402431
#define TSFC_BESSEL_SQRT1OPI 5.641895835477562869480794515607725858441E-1
#define TSFC_BESSEL_SQRT3 1.732050807568877293527446341505872366943

/* ------------------------------------------------------------------------- */
/* Helpers: polevl.h, trig.h and the Gamma function                          */
/* ------------------------------------------------------------------------- */

static inline double tsfc_bessel_polevl(double x, const double coef[], int N)
{
    const double *p = coef;
    double ans = *p++;
    int i = N;

    do {
        ans = ans * x + *p++;
    } while (--i);
    return ans;
}

static inline double tsfc_bessel_p1evl(double x, const double coef[], int N)
{
    const double *p = coef;
    double ans = x + *p++;
    int i = N - 1;

    do {
        ans = ans * x + *p++;
    } while (--i);
    return ans;
}

/* sin(pi * x), exact at the integers */
static inline double tsfc_bessel_sinpi(double x)
{
    double s = 1.0;
    double r;

    if (signbit(x)) {
        x = -x;
        s = -1.0;
    }
    r = fmod(x, 2.0);
    if (r < 0.5) {
        return s * sin(TSFC_BESSEL_PI * r);
    } else if (r > 1.5) {
        return s * sin(TSFC_BESSEL_PI * (r - 2.0));
    } else {
        return -s * sin(TSFC_BESSEL_PI * (r - 1.0));
    }
}

/* cos(pi * x), exact at the half-integers */
static inline double tsfc_bessel_cospi(double x)
{
    double r;

    if (x < 0.0) {
        x = -x;
    }
    r = fmod(x, 2.0);
    if (r == 0.5) {
        return 0.0;
    }
    if (r < 1.0) {
        return -sin(TSFC_BESSEL_PI * (r - 0.5));
    } else {
        return sin(TSFC_BESSEL_PI * (r - 1.5));
    }
}

/* 1 / Gamma(x), which is zero at the poles of Gamma */
static inline double tsfc_bessel_rgamma(double x)
{
    if (x <= 0.0 && x == floor(x)) {
        return 0.0;
    }
    return 1.0 / tgamma(x);
}

/* log|Gamma(x)|, with the sign of Gamma(x) in *sign */
static inline double tsfc_bessel_lgam_sgn(double x, int *sign)
{
    *sign = 1;
    if (x < 0.0 && x != floor(x) && fmod(floor(x), 2.0) != 0.0) {
        *sign = -1;
    }
    return lgamma(x);
}

/* ------------------------------------------------------------------------- */
/* Airy functions: cephes/airy.h                                             */
/* ------------------------------------------------------------------------- */

static const double tsfc_bessel_airy_c1 = 0.35502805388781723926;
static const double tsfc_bessel_airy_c2 = 0.258819403792806798405;
static const double tsfc_bessel_MAXAIRY = 103.892;

static const double tsfc_bessel_airy_AN[8] = {
    3.46538101525629032477E-1, 1.20075952739645805542E1, 7.62796053615234516538E1, 1.68089224934630576269E2,
    1.59756391350164413639E2,  7.05360906840444183113E1, 1.40264691163389668864E1, 9.99999999999999995305E-1,
};
static const double tsfc_bessel_airy_AD[8] = {
    5.67594532638770212846E-1, 1.47562562584847203173E1, 8.45138970141474626562E1, 1.77318088145400459522E2,
    1.64234692871529701831E2,  7.14778400825575695274E1, 1.40959135607834029598E1, 1.00000000000000000470E0,
};
static const double tsfc_bessel_airy_APN[8] = {
    6.13759184814035759225E-1, 1.47454670787755323881E1, 8.20584123476060982430E1, 1.71184781360976385540E2,
    1.59317847137141783523E2,  6.99778599330103016170E1, 1.39470856980481566958E1, 1.00000000000000000550E0,
};
static const double tsfc_bessel_airy_APD[8] = {
    3.34203677749736953049E-1, 1.11810297306158156705E1, 7.11727352147859965283E1, 1.58778084372838313640E2,
    1.53206427475809220834E2,  6.86752304592780337944E1, 1.38498634758259442477E1, 9.99999999999999994502E-1,
};
static const double tsfc_bessel_airy_BN16[5] = {
    -2.53240795869364152689E-1, 5.75285167332467384228E-1,  -3.29907036873225371650E-1,
    6.44404068948199951727E-2,  -3.82519546641336734394E-3,
};
static const double tsfc_bessel_airy_BD16[5] = {
    -7.15685095054035237902E0, 1.06039580715664694291E1,   -5.23246636471251500874E0,
    9.57395864378383833152E-1, -5.50828147163549611107E-2,
};
static const double tsfc_bessel_airy_BPPN[5] = {
    4.65461162774651610328E-1,  -1.08992173800493920734E0, 6.38800117371827987759E-1,
    -1.26844349553102907034E-1, 7.62487844342109852105E-3,
};
static const double tsfc_bessel_airy_BPPD[5] = {
    -8.70622787633159124240E0, 1.38993162704553213172E1,   -7.14116144616431159572E0,
    1.34008595960680518666E0,  -7.84273211323341930448E-2,
};
static const double tsfc_bessel_airy_AFN[9] = {
    -1.31696323418331795333E-1, -6.26456544431912369773E-1, -6.93158036036933542233E-1,
    -2.79779981545119124951E-1, -4.91900132609500318020E-2, -4.06265923594885404393E-3,
    -1.59276496239262096340E-4, -2.77649108155232920844E-6, -1.67787698489114633780E-8,
};
static const double tsfc_bessel_airy_AFD[9] = {
    1.33560420706553243746E1,  3.26825032795224613948E1,  2.67367040941499554804E1,
    9.18707402907259625840E0,  1.47529146771666414581E0,  1.15687173795188044134E-1,
    4.40291641615211203805E-3, 7.54720348287414296618E-5, 4.51850092970580378464E-7,
};
static const double tsfc_bessel_airy_AGN[11] = {
    1.97339932091685679179E-2, 3.91103029615688277255E-1, 1.06579897599595591108E0,   9.39169229816650230044E-1,
    3.51465656105547619242E-1, 6.33888919628925490927E-2, 5.85804113048388458567E-3,  2.82851600836737019778E-4,
    6.98793669997260967291E-6, 8.11789239554389293311E-8, 3.41551784765923618484E-10,
};
static const double tsfc_bessel_airy_AGD[10] = {
    9.30892908077441974853E0,  1.98352928718312140417E1,  1.55646628932864612953E1,  5.47686069422975497931E0,
    9.54293611618961883998E-1, 8.64580826352392193095E-2, 4.12656523824222607191E-3, 1.01259085116509135510E-4,
    1.17166733214413521882E-6, 4.91834570062930015649E-9,
};
static const double tsfc_bessel_airy_APFN[9] = {
    1.85365624022535566142E-1, 8.86712188052584095637E-1, 9.87391981747398547272E-1,
    4.01241082318003734092E-1, 7.10304926289631174579E-2, 5.90618657995661810071E-3,
    2.33051409401776799569E-4, 4.08718778289035454598E-6, 2.48379932900442457853E-8,
};
static const double tsfc_bessel_airy_APFD[9] = {
    1.47345854687502542552E1,  3.75423933435489594466E1,  3.14657751203046424330E1,
    1.09969125207298778536E1,  1.78885054766999417817E0,  1.41733275753662636873E-1,
    5.44066067017226003627E-3, 9.39421290654511171663E-5, 5.65978713036027009243E-7,
};
static const double tsfc_bessel_airy_APGN[11] = {
    -3.55615429033082288335E-2, -6.37311518129435504426E-1,  -1.70856738884312371053E0,
    -1.50221872117316635393E0,  -5.63606665822102676611E-1,  -1.02101031120216891789E-1,
    -9.48396695961445269093E-3, -4.60325307486780994357E-4,  -1.14300836484517375919E-5,
    -1.33415518685547420648E-7, -5.63803833958893494476E-10,
};
static const double tsfc_bessel_airy_APGD[11] = {
    9.85865801696130355144E0,  2.16401867356585941885E1,  1.73130776389749389525E1,  6.17872175280828766327E0,
    1.08848694396321495475E0,  9.95005543440888479402E-2, 4.78468199683886610842E-3, 1.18159633322838625562E-4,
    1.37480673554219441465E-6, 5.79912514929147598821E-9,
};

static inline int tsfc_bessel_airy(double x, double *ai, double *aip, double *bi, double *bip)
{
    double z, zz, t, f, g, uf, ug, k, zeta, theta;
    int domflg = 0;

    if (x > tsfc_bessel_MAXAIRY) {
        *ai = 0;
        *aip = 0;
        *bi = INFINITY;
        *bip = INFINITY;
        return -1;
    }

    if (x < -2.09) {
        t = sqrt(-x);
        zeta = -2.0 * x * t / 3.0;
        t = sqrt(t);
        k = TSFC_BESSEL_SQRT1OPI / t;
        z = 1.0 / zeta;
        zz = z * z;
        uf = 1.0 + zz * tsfc_bessel_polevl(zz, tsfc_bessel_airy_AFN, 8) / tsfc_bessel_p1evl(zz, tsfc_bessel_airy_AFD, 9);
        ug = z * tsfc_bessel_polevl(zz, tsfc_bessel_airy_AGN, 10) / tsfc_bessel_p1evl(zz, tsfc_bessel_airy_AGD, 10);
        theta = zeta + 0.25 * TSFC_BESSEL_PI;
        f = sin(theta);
        g = cos(theta);
        *ai = k * (f * uf - g * ug);
        *bi = k * (g * uf + f * ug);
        uf = 1.0 + zz * tsfc_bessel_polevl(zz, tsfc_bessel_airy_APFN, 8) / tsfc_bessel_p1evl(zz, tsfc_bessel_airy_APFD, 9);
        ug = z * tsfc_bessel_polevl(zz, tsfc_bessel_airy_APGN, 10) / tsfc_bessel_p1evl(zz, tsfc_bessel_airy_APGD, 10);
        k = TSFC_BESSEL_SQRT1OPI * t;
        *aip = -k * (g * uf + f * ug);
        *bip = k * (f * uf - g * ug);
        return 0;
    }

    if (x >= 2.09) { /* cbrt(9) */
        domflg = 5;
        t = sqrt(x);
        zeta = 2.0 * x * t / 3.0;
        g = exp(zeta);
        t = sqrt(t);
        k = 2.0 * t * g;
        z = 1.0 / zeta;
        f = tsfc_bessel_polevl(z, tsfc_bessel_airy_AN, 7) / tsfc_bessel_polevl(z, tsfc_bessel_airy_AD, 7);
        *ai = TSFC_BESSEL_SQRT1OPI * f / k;
        k = -0.5 * TSFC_BESSEL_SQRT1OPI * t / g;
        f = tsfc_bessel_polevl(z, tsfc_bessel_airy_APN, 7) / tsfc_bessel_polevl(z, tsfc_bessel_airy_APD, 7);
        *aip = f * k;

        if (x > 8.3203353) { /* zeta > 16 */
            f = z * tsfc_bessel_polevl(z, tsfc_bessel_airy_BN16, 4) / tsfc_bessel_p1evl(z, tsfc_bessel_airy_BD16, 5);
            k = TSFC_BESSEL_SQRT1OPI * g;
            *bi = k * (1.0 + f) / t;
            f = z * tsfc_bessel_polevl(z, tsfc_bessel_airy_BPPN, 4) / tsfc_bessel_p1evl(z, tsfc_bessel_airy_BPPD, 5);
            *bip = k * t * (1.0 + f);
            return 0;
        }
    }

    f = 1.0;
    g = x;
    t = 1.0;
    uf = 1.0;
    ug = x;
    k = 1.0;
    z = x * x * x;
    while (t > TSFC_BESSEL_MACHEP) {
        uf *= z;
        k += 1.0;
        uf /= k;
        ug *= z;
        k += 1.0;
        ug /= k;
        uf /= k;
        f += uf;
        k += 1.0;
        ug /= k;
        g += ug;
        t = fabs(uf / f);
    }
    uf = tsfc_bessel_airy_c1 * f;
    ug = tsfc_bessel_airy_c2 * g;
    if ((domflg & 1) == 0) {
        *ai = uf - ug;
    }
    if ((domflg & 2) == 0) {
        *bi = TSFC_BESSEL_SQRT3 * (uf + ug);
    }

    /* the derivative of ai */
    k = 4.0;
    uf = x * x / 2.0;
    ug = z / 3.0;
    f = uf;
    g = 1.0 + ug;
    uf /= 3.0;
    t = 1.0;
    while (t > TSFC_BESSEL_MACHEP) {
        uf *= z;
        ug /= k;
        k += 1.0;
        ug *= z;
        uf /= k;
        f += uf;
        k += 1.0;
        ug /= k;
        uf /= k;
        g += ug;
        k += 1.0;
        t = fabs(ug / g);
    }
    uf = tsfc_bessel_airy_c1 * f;
    ug = tsfc_bessel_airy_c2 * g;
    if ((domflg & 4) == 0) {
        *aip = uf - ug;
    }
    if ((domflg & 8) == 0) {
        *bip = TSFC_BESSEL_SQRT3 * (uf + ug);
    }
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Bessel function of the first kind: cephes/jv.h                            */
/* ------------------------------------------------------------------------- */

/* Reduce the order by backward recurrence. AMS55 #9.1.27 and 9.1.73. */
static inline double tsfc_bessel_jv_recur(double *n, double x, double *newn, int cancel)
{
    double pkm2, pkm1, pk, qkm2, qkm1;
    double k, ans, qk, xk, yk, r, t, kf;
    const double big = 1.44115188075855872E+17;
    int nflag, ctr;
    int miniter, maxiter;

    /* Continued fraction for Jn(x)/Jn-1(x), AMS 9.1.73.
     * It starts to converge when (|n| + m) > |x|. */
    maxiter = 22000;
    miniter = fabs(x) - fabs(*n);
    if (miniter < 1) {
        miniter = 1;
    }

    if (*n < 0.0) {
        nflag = 1;
    } else {
        nflag = 0;
    }

fstart:
    pkm2 = 0.0;
    qkm2 = 1.0;
    pkm1 = x;
    qkm1 = *n + *n;
    xk = -x * x;
    yk = qkm1;
    ans = 0.0; /* ans=0.0 ensures that t=1.0 in the first iteration */
    ctr = 0;
    do {
        yk += 2.0;
        pk = pkm1 * yk + pkm2 * xk;
        qk = qkm1 * yk + qkm2 * xk;
        pkm2 = pkm1;
        pkm1 = pk;
        qkm2 = qkm1;
        qkm1 = qk;

        /* check convergence */
        if (qk != 0 && ctr > miniter) {
            r = pk / qk;
        } else {
            r = 0.0;
        }

        if (r != 0) {
            t = fabs((ans - r) / r);
            ans = r;
        } else {
            t = 1.0;
        }

        if (++ctr > maxiter) {
            goto done;
        }
        if (t < TSFC_BESSEL_MACHEP) {
            goto done;
        }

        /* renormalize coefficients */
        if (fabs(pk) > big) {
            pkm2 /= big;
            pkm1 /= big;
            qkm2 /= big;
            qkm1 /= big;
        }
    } while (t > TSFC_BESSEL_MACHEP);

done:
    if (ans == 0) {
        ans = 1.0;
    }

    /* Change n to n-1 if n < 0 and the continued fraction is small */
    if (nflag > 0) {
        if (fabs(ans) < 0.125) {
            nflag = -1;
            *n = *n - 1.0;
            goto fstart;
        }
    }

    kf = *newn;

    /* backward recurrence
     *              2k
     *  J   (x)  =  --- J (x)  -  J   (x)
     *   k-1         x   k         k+1
     */
    pk = 1.0;
    pkm1 = 1.0 / ans;
    k = *n - 1.0;
    r = 2 * k;
    do {
        pkm2 = (pkm1 * r - pk * x) / x;
        pk = pkm1;
        pkm1 = pkm2;
        r -= 2.0;
        k -= 1.0;
    } while (k > (kf + 0.5));

    /* Take the larger of the last two iterates
     * on the theory that it may have less cancellation error. */
    if (cancel) {
        if ((kf >= 0.0) && (fabs(pk) > fabs(pkm1))) {
            k += 1.0;
            pkm2 = pk;
        }
    }
    *newn = k;
    return pkm2;
}

/* Ascending power series for Jv(x). AMS55 #9.1.10. */
static inline double tsfc_bessel_jv_jvs(double n, double x)
{
    double t, u, y, z, k;
    int ex, sgngam;

    z = -x * x / 4.0;
    u = 1.0;
    y = u;
    k = 1.0;
    t = 1.0;

    while (t > TSFC_BESSEL_MACHEP) {
        u *= z / (k * (n + k));
        y += u;
        k += 1.0;
        if (y != 0) {
            t = fabs(u / y);
        }
    }
    t = frexp(0.5 * x, &ex);
    ex = ex * n;
    if ((ex > -1023) && (ex < 1023) && (n > 0.0) && (n < (TSFC_BESSEL_MAXGAM - 1.0))) {
        t = pow(0.5 * x, n) * tsfc_bessel_rgamma(n + 1.0);
        y *= t;
    } else {
        t = n * log(0.5 * x) - tsfc_bessel_lgam_sgn(n + 1.0, &sgngam);
        if (y < 0) {
            sgngam = -sgngam;
            y = -y;
        }
        t += log(y);
        if (t < -TSFC_BESSEL_MAXLOG) {
            return 0.0;
        }
        if (t > TSFC_BESSEL_MAXLOG) {
            return sgngam * INFINITY;
        }
        y = sgngam * exp(t);
    }
    return y;
}

/* Hankel's asymptotic expansion for large x. AMS55 #9.2.5. */
static inline double tsfc_bessel_jv_hankel(double n, double x)
{
    double t, u, z, k, sign, conv;
    double p, q, j, m, pp, qq;
    int flag;

    m = 4.0 * n * n;
    j = 1.0;
    z = 8.0 * x;
    k = 1.0;
    p = 1.0;
    u = (m - 1.0) / z;
    q = u;
    sign = 1.0;
    conv = 1.0;
    flag = 0;
    t = 1.0;
    pp = 1.0e38;
    qq = 1.0e38;

    while (t > TSFC_BESSEL_MACHEP) {
        k += 2.0;
        j += 1.0;
        sign = -sign;
        u *= (m - k * k) / (j * z);
        p += sign * u;
        k += 2.0;
        j += 1.0;
        u *= (m - k * k) / (j * z);
        q += sign * u;
        t = fabs(u / p);
        if (t < conv) {
            conv = t;
            qq = q;
            pp = p;
            flag = 1;
        }
        /* stop if the terms start getting larger */
        if ((flag != 0) && (t > conv)) {
            break;
        }
    }

    u = x - (0.5 * n + 0.25) * TSFC_BESSEL_PI;
    t = sqrt(2.0 / (TSFC_BESSEL_PI * x)) * (pp * cos(u) - qq * sin(u));
    return t;
}

/* Asymptotic expansion for transition region, n large and x close to n.
 * AMS55 #9.3.23. */
static const double tsfc_bessel_jv_PF2[] = {-9.0000000000000000000e-2, 8.5714285714285714286e-2};
static const double tsfc_bessel_jv_PF3[] = {1.3671428571428571429e-1, -5.4920634920634920635e-2,
                                            -4.4444444444444444444e-3};
static const double tsfc_bessel_jv_PF4[] = {1.3500000000000000000e-3, -1.6036054421768707483e-1,
                                            4.2590187590187590188e-2, 2.7330447330447330447e-3};
static const double tsfc_bessel_jv_PG1[] = {-2.4285714285714285714e-1, 1.4285714285714285714e-2};
static const double tsfc_bessel_jv_PG2[] = {-9.0000000000000000000e-3, 1.9396825396825396825e-1,
                                            -1.1746031746031746032e-2};
static const double tsfc_bessel_jv_PG3[] = {1.9607142857142857143e-2, -1.5983694083694083694e-1,
                                            6.3838383838383838384e-3};

static inline double tsfc_bessel_jv_jnt(double n, double x)
{
    double z, zz, z3;
    double cbn, n23, cbtwo;
    double ai, aip, bi, bip;
    double nk, fk, gk, pp, qq;
    double F[5], G[4];
    int k;

    cbn = cbrt(n);
    z = (x - n) / cbn;
    cbtwo = cbrt(2.0);

    /* Airy function */
    zz = -cbtwo * z;
    tsfc_bessel_airy(zz, &ai, &aip, &bi, &bip);

    /* polynomials in expansion */
    zz = z * z;
    z3 = zz * z;
    F[0] = 1.0;
    F[1] = -z / 5.0;
    F[2] = tsfc_bessel_polevl(z3, tsfc_bessel_jv_PF2, 1) * zz;
    F[3] = tsfc_bessel_polevl(z3, tsfc_bessel_jv_PF3, 2);
    F[4] = tsfc_bessel_polevl(z3, tsfc_bessel_jv_PF4, 3) * z;
    G[0] = 0.3 * zz;
    G[1] = tsfc_bessel_polevl(z3, tsfc_bessel_jv_PG1, 1);
    G[2] = tsfc_bessel_polevl(z3, tsfc_bessel_jv_PG2, 2) * z;
    G[3] = tsfc_bessel_polevl(z3, tsfc_bessel_jv_PG3, 2) * zz;

    pp = 0.0;
    qq = 0.0;
    nk = 1.0;
    n23 = cbrt(n * n);

    for (k = 0; k <= 4; k++) {
        fk = F[k] * nk;
        pp += fk;
        if (k != 4) {
            gk = G[k] * nk;
            qq += gk;
        }
        nk /= n23;
    }

    fk = cbtwo * ai * pp / cbn + cbrt(4.0) * aip * qq / n;
    return fk;
}

/* Asymptotic expansion for large n. AMS55 #9.3.35. */
static const double tsfc_bessel_jv_lambda[] = {
    1.0,
    1.041666666666666666666667E-1,
    8.355034722222222222222222E-2,
    1.282265745563271604938272E-1,
    2.918490264641404642489712E-1,
    8.816272674437576524187671E-1,
    3.321408281862767544702647E+0,
    1.499576298686255465867237E+1,
    7.892301301158651813848139E+1,
    4.744515388682643231611949E+2,
    3.207490090890661934704328E+3,
};
static const double tsfc_bessel_jv_mu[] = {
    1.0,
    -1.458333333333333333333333E-1,
    -9.874131944444444444444444E-2,
    -1.433120539158950617283951E-1,
    -3.172272026784135480967078E-1,
    -9.424291479571202491373028E-1,
    -3.511203040826354261542798E+0,
    -1.572726362036804512982712E+1,
    -8.228143909718594444224656E+1,
    -4.923553705236705240352022E+2,
    -3.316218568547972508762102E+3,
};
static const double tsfc_bessel_jv_P1[] = {-2.083333333333333333333333E-1, 1.250000000000000000000000E-1};
static const double tsfc_bessel_jv_P2[] = {3.342013888888888888888889E-1, -4.010416666666666666666667E-1,
                                           7.031250000000000000000000E-2};
static const double tsfc_bessel_jv_P3[] = {-1.025812596450617283950617E+0, 1.846462673611111111111111E+0,
                                           -8.912109375000000000000000E-1, 7.324218750000000000000000E-2};
static const double tsfc_bessel_jv_P4[] = {4.669584423426247427983539E+0, -1.120700261622299382716049E+1,
                                           8.789123535156250000000000E+0, -2.364086914062500000000000E+0,
                                           1.121520996093750000000000E-1};
static const double tsfc_bessel_jv_P5[] = {-2.8212072558200244877E1, 8.4636217674600734632E1,
                                           -9.1818241543240017361E1, 4.2534998745388454861E1,
                                           -7.3687943594796316964E0, 2.27108001708984375E-1};
static const double tsfc_bessel_jv_P6[] = {2.1257013003921712286E2,  -7.6525246814118164230E2,
                                           1.0599904525279998779E3,  -6.9957962737613254123E2,
                                           2.1819051174421159048E2,  -2.6491430486951555525E1,
                                           5.7250142097473144531E-1};
static const double tsfc_bessel_jv_P7[] = {-1.9194576623184069963E3, 8.0617221817373093845E3,
                                           -1.3586550006434137439E4, 1.1655393336864533248E4,
                                           -5.3056469786134031084E3, 1.2009029132163524628E3,
                                           -1.0809091978839465550E2, 1.7277275025844573975E0};

static inline double tsfc_bessel_jv_jnx(double n, double x)
{
    double zeta, sqz, zz, zp, np;
    double cbn, n23, t, z, sz;
    double pp, qq, z32i, zzi;
    double ak, bk, akl, bkl;
    int sign, doa, dob, nflg, k, s, tk, tkp1, m;
    double u[8];
    double ai, aip, bi, bip;

    /* Test for x very close to n. Use expansion for transition region if so. */
    cbn = cbrt(n);
    z = (x - n) / cbn;
    if (fabs(z) <= 0.7) {
        return tsfc_bessel_jv_jnt(n, x);
    }

    z = x / n;
    zz = 1.0 - z * z;
    if (zz == 0.0) {
        return 0.0;
    }

    if (zz > 0.0) {
        sz = sqrt(zz);
        t = 1.5 * (log((1.0 + sz) / z) - sz); /* zeta ** 3/2 */
        zeta = cbrt(t * t);
        nflg = 1;
    } else {
        sz = sqrt(-zz);
        t = 1.5 * (sz - acos(1.0 / z));
        zeta = -cbrt(t * t);
        nflg = -1;
    }
    z32i = fabs(1.0 / t);
    sqz = cbrt(t);

    /* Airy function */
    n23 = cbrt(n * n);
    t = n23 * zeta;
    tsfc_bessel_airy(t, &ai, &aip, &bi, &bip);

    /* polynomials in expansion */
    u[0] = 1.0;
    zzi = 1.0 / zz;
    u[1] = tsfc_bessel_polevl(zzi, tsfc_bessel_jv_P1, 1) / sz;
    u[2] = tsfc_bessel_polevl(zzi, tsfc_bessel_jv_P2, 2) / zz;
    u[3] = tsfc_bessel_polevl(zzi, tsfc_bessel_jv_P3, 3) / (sz * zz);
    pp = zz * zz;
    u[4] = tsfc_bessel_polevl(zzi, tsfc_bessel_jv_P4, 4) / pp;
    u[5] = tsfc_bessel_polevl(zzi, tsfc_bessel_jv_P5, 5) / (pp * sz);
    pp *= zz;
    u[6] = tsfc_bessel_polevl(zzi, tsfc_bessel_jv_P6, 6) / pp;
    u[7] = tsfc_bessel_polevl(zzi, tsfc_bessel_jv_P7, 7) / (pp * sz);

    pp = 0.0;
    qq = 0.0;
    np = 1.0;
    /* flags to stop when terms get larger */
    doa = 1;
    dob = 1;
    akl = INFINITY;
    bkl = INFINITY;

    for (k = 0; k <= 3; k++) {
        tk = 2 * k;
        tkp1 = tk + 1;
        zp = 1.0;
        ak = 0.0;
        bk = 0.0;
        for (s = 0; s <= tk; s++) {
            if (doa) {
                if ((s & 3) > 1) {
                    sign = nflg;
                } else {
                    sign = 1;
                }
                ak += sign * tsfc_bessel_jv_mu[s] * zp * u[tk - s];
            }

            if (dob) {
                m = tkp1 - s;
                if (((m + 1) & 3) > 1) {
                    sign = nflg;
                } else {
                    sign = 1;
                }
                bk += sign * tsfc_bessel_jv_lambda[s] * zp * u[m];
            }
            zp *= z32i;
        }

        if (doa) {
            ak *= np;
            t = fabs(ak);
            if (t < akl) {
                akl = t;
                pp += ak;
            } else {
                doa = 0;
            }
        }

        if (dob) {
            bk += tsfc_bessel_jv_lambda[tkp1] * zp * u[0];
            bk *= -np / sqz;
            t = fabs(bk);
            if (t < bkl) {
                bkl = t;
                qq += bk;
            } else {
                dob = 0;
            }
        }
        if (np < TSFC_BESSEL_MACHEP) {
            break;
        }
        np /= n * n;
    }

    /* normalizing factor ( 4*zeta/(1 - z**2) )**1/4 */
    t = 4.0 * zeta / zz;
    t = sqrt(sqrt(t));

    t *= ai * pp / cbrt(n) + aip * qq / (n23 * n);
    return t;
}

static inline __attribute__((unused)) double tsfc_cyl_bessel_j(double n, double x)
{
    double k, q, t, y, an;
    int i, sign, nint;

    if (isnan(n) || isnan(x)) {
        return NAN;
    }

    nint = 0; /* Flag for integer n */
    sign = 1; /* Flag for sign inversion */
    an = fabs(n);
    y = floor(an);
    if (y == an) {
        nint = 1;
        i = an - 16384.0 * floor(an / 16384.0);
        if (n < 0.0) {
            if (i & 1) {
                sign = -sign;
            }
            n = an;
        }
        if (x < 0.0) {
            if (i & 1) {
                sign = -sign;
            }
            x = -x;
        }
        if (n == 0.0) {
            return j0(x);
        }
        if (n == 1.0) {
            return sign * j1(x);
        }
    }

    if ((x < 0.0) && (y != an)) {
        return NAN;
    }

    if (x == 0 && n < 0 && !nint) {
        return INFINITY * tsfc_bessel_rgamma(n + 1);
    }

    y = fabs(x);

    if (y * y < fabs(n + 1) * TSFC_BESSEL_MACHEP) {
        return sign * pow(0.5 * x, n) * tsfc_bessel_rgamma(n + 1);
    }

    k = 3.6 * sqrt(y);
    t = 3.6 * sqrt(an);
    if ((y < t) && (an > 21.0)) {
        return sign * tsfc_bessel_jv_jvs(n, x);
    }
    if ((an < k) && (y > 21.0)) {
        return sign * tsfc_bessel_jv_hankel(n, x);
    }

    if (an < 500.0) {
        /* Note: if x is too large, the continued fraction will fail; but then the
         * Hankel expansion can be used. */
        if (nint != 0) {
            k = 0.0;
            q = tsfc_bessel_jv_recur(&n, x, &k, 1);
            if (!isfinite(q)) {
                /* J_k / J_n overflowed, so J_n is tiny and x is small relative to n */
                return sign * tsfc_bessel_jv_jvs(n, x);
            }
            if (k == 0.0) {
                y = j0(x) / q;
                goto done;
            }
            if (k == 1.0) {
                y = j1(x) / q;
                goto done;
            }
        }

        if (an > 2.0 * y) {
            goto rlarger;
        }

        if ((n >= 0.0) && (n < 20.0) && (y > 6.0) && (y < 20.0)) {
            /* Recur backwards from a larger value of n */
        rlarger:
            k = n;

            y = y + an + 1.0;
            if (y < 30.0) {
                y = 30.0;
            }
            y = n + floor(y - n);
            q = tsfc_bessel_jv_recur(&y, x, &k, 0);
            if (!isfinite(q)) {
                /* The recurrence overflowed, so x is small relative to n */
                y = tsfc_bessel_jv_jvs(n, x);
                goto done;
            }
            y = tsfc_bessel_jv_jvs(y, x) * q;
            goto done;
        }

        if (k <= 30.0) {
            k = 2.0;
        } else if (k < 90.0) {
            k = (3 * k) / 4;
        }
        if (an > (k + 3.0)) {
            if (n < 0.0) {
                k = -k;
            }
            q = n - floor(n);
            k = floor(k) + q;
            if (n > 0.0) {
                q = tsfc_bessel_jv_recur(&n, x, &k, 1);
            } else {
                t = k;
                k = n;
                q = tsfc_bessel_jv_recur(&t, x, &k, 1);
                k = t;
            }
            if (q == 0.0) {
                y = 0.0;
                goto done;
            }
        } else {
            k = n;
            q = 1.0;
        }

        /* boundary between convergence of
         * power series and Hankel expansion */
        y = fabs(k);
        if (y < 26.0) {
            t = (0.0083 * y + 0.09) * y + 12.9;
        } else {
            t = 0.9 * y;
        }

        if (x > t) {
            y = tsfc_bessel_jv_hankel(k, x);
        } else {
            y = tsfc_bessel_jv_jvs(k, x);
        }
        if (n > 0.0) {
            y /= q;
        } else {
            y *= q;
        }
    } else {
        /* For large n, use the uniform expansion or the transitional expansion.
         * But if x is of the order of n**2, these may blow up, whereas the
         * Hankel expansion will then work. */
        if (n < 0.0) {
            y = NAN;
            goto done;
        }
        t = x / n;
        t /= n;
        if (t > 0.3) {
            y = tsfc_bessel_jv_hankel(n, x);
        } else {
            y = tsfc_bessel_jv_jnx(n, x);
        }
    }

done:
    return sign * y;
}

/* ------------------------------------------------------------------------- */
/* Bessel function of the second kind: cephes/yv.h                           */
/* ------------------------------------------------------------------------- */

/* Y_v(x) = (cos(pi v) J_v(x) - J_{-v}(x)) / sin(pi v) for non-integer v,
 * as in cephes/yv.h. */
static inline double tsfc_bessel_yv_reflect(double v, double x)
{
    double y = (tsfc_bessel_cospi(v) * tsfc_cyl_bessel_j(v, x) - tsfc_cyl_bessel_j(-v, x)) / tsfc_bessel_sinpi(v);

    if (isinf(y) && v > 0) {
        return -INFINITY;
    }
    return y;
}

static inline __attribute__((unused)) double tsfc_cyl_bessel_y(double v, double x)
{
    double u, prev, current, next;
    int k, n;

    if (isnan(v) || isnan(x)) {
        return NAN;
    }
    if (x < 0.0) {
        return NAN;
    }
    if (v == floor(v)) {
        if (fabs(v) <= 2147483647.0) {
            return yn((int) v, x);
        }
        /* Zero in denominator. */
        return NAN;
    }
    if (v < 0.0) {
        /* Y_{-w} = sin(pi w) J_w + cos(pi w) Y_w with w = -v, DLMF 10.4.2 */
        double c = tsfc_bessel_cospi(-v);
        double yw = tsfc_cyl_bessel_y(-v, x);

        return tsfc_bessel_sinpi(-v) * tsfc_cyl_bessel_j(-v, x) + (c == 0.0 ? 0.0 : c * yw);
    }
    if (x == 0.0) {
        return -INFINITY;
    }
    if (v < 2.0 || v > 1e4) {
        return tsfc_bessel_yv_reflect(v, x);
    }
    /* The reflection formula needs J of large negative order, which is
     * inaccurate. Instead, recur forward from Y_{u-1} and Y_u, 1 < u < 2,
     * which is stable for Y (DLMF 10.6.1). This step is not in cephes/yv.h. */
    n = (int) floor(v) - 1;
    u = v - n;
    prev = tsfc_bessel_yv_reflect(u - 1.0, x);
    current = tsfc_bessel_yv_reflect(u, x);
    for (k = 0; k < n && isfinite(current); k++) {
        next = 2.0 * (u + k) / x * current - prev;
        prev = current;
        current = next;
    }
    return current;
}

/* ------------------------------------------------------------------------- */
/* Modified Bessel functions: cephes/scipy_iv.h                              */
/* ------------------------------------------------------------------------- */

/* Iv from (AMS5 9.7.1), asymptotic expansion for large |z|
 * Iv ~ exp(x)/sqrt(2 pi x) ( 1 + (4*v*v-1)/8x + (4*v*v-1)(4*v*v-9)/8x/2! + ...) */
static inline double tsfc_bessel_iv_asymptotic(double v, double x)
{
    double mu;
    double sum, term, prefactor, factor;
    int k;

    prefactor = exp(x) / sqrt(2 * TSFC_BESSEL_PI * x);

    if (prefactor == INFINITY) {
        return prefactor;
    }

    mu = 4 * v * v;
    sum = 1.0;
    term = 1.0;
    k = 1;

    do {
        factor = (mu - (2 * k - 1) * (2 * k - 1)) / (8 * x) / k;
        if (k > 100) {
            /* didn't converge */
            break;
        }
        term *= -factor;
        sum += term;
        ++k;
    } while (fabs(term) > TSFC_BESSEL_MACHEP * fabs(sum));
    return sum * prefactor;
}

/* Uniform asymptotic expansion factors, (AMS5 9.3.9; AMS5 9.3.10).
 * Only the nonzero coefficients of the polynomials u_k(t) are stored here:
 * row n holds the coefficients of t^(3n), t^(3n-2), ..., t^n, whereas
 * scipy_iv.h stores all 31 coefficients of each u_k. */
#define TSFC_BESSEL_IV_N_UFACTORS 11

static const double tsfc_bessel_iv_ufactors[TSFC_BESSEL_IV_N_UFACTORS][11] = {
    {1},
    {-0.20833333333333334, 0.125},
    {0.3342013888888889, -0.40104166666666669, 0.0703125},
    {-1.0258125964506173, 1.8464626736111112, -0.89121093750000002, 0.0732421875},
    {4.6695844234262474, -11.207002616222995, 8.78912353515625, -2.3640869140624998, 0.112152099609375},
    {-28.212072558200244, 84.636217674600744, -91.818241543240035, 42.534998745388457, -7.3687943594796312,
     0.22710800170898438},
    {212.5701300392171, -765.25246814118157, 1059.9904525279999, -699.57962737613275, 218.19051174421159,
     -26.491430486951554, 0.57250142097473145},
    {-1919.4576623184068, 8061.7221817373083, -13586.550006434136, 11655.393336864536, -5305.6469786134048,
     1200.9029132163525, -108.09091978839464, 1.7277275025844574},
    {20204.291330966149, -96980.598388637503, 192547.0012325315, -203400.17728041555, 122200.46498301747,
     -41192.654968897557, 7109.5143024893641, -493.915304773088, 6.074042001273483},
    {-242919.18790055133, 1311763.6146629769, -2998015.9185381061, 3763271.2976564039, -2813563.2265865342,
     1268365.2733216248, -331645.17248456361, 45218.768981362737, -2499.8304818112092, 24.380529699556064},
    {3284469.8530720375, -19706819.11843222, 50952602.492664628, -74105148.211532637, 66344512.274729028,
     -37567176.660763353, 13288767.166421819, -2785618.1280864552, 308186.40461266245, -13886.089753717039,
     110.01714026924674},
};

/* Iv, Kv from (AMS5 9.7.7 + 9.7.8), asymptotic expansion for large v */
static inline void tsfc_bessel_ikv_asymptotic_uniform(double v, double x, double *i_value, double *k_value)
{
    double i_prefactor, i_scale = 1, k_prefactor;
    double t, t2, eta, z;
    double i_sum, k_sum, term = 0, divisor;
    int k, n;
    int sign = 1;
    int small, prev_small = 0;

    if (v < 0) {
        /* Negative v; compute I_{-v} and K_{-v} and use (AMS 9.6.2) */
        sign = -1;
        v = -v;
    }

    z = x / v;
    t = 1 / sqrt(1 + z * z);
    t2 = t * t;
    eta = sqrt(1 + z * z) + log(z / (1 + 1 / t));

    i_prefactor = sqrt(t / (2 * TSFC_BESSEL_PI * v));
    if (v * eta > TSFC_BESSEL_MAXLOG) {
        /* exp(v * eta) overflows: apply exp(v * eta / 2) here and once more to the sum */
        i_scale = exp(0.5 * v * eta);
        i_prefactor *= i_scale;
    } else {
        i_prefactor *= exp(v * eta);
    }
    i_sum = 1.0;

    k_prefactor = sqrt(TSFC_BESSEL_PI * t / (2 * v)) * exp(-v * eta);
    k_sum = 1.0;

    divisor = v;
    for (n = 1; n < TSFC_BESSEL_IV_N_UFACTORS; ++n) {
        /* Evaluate u_n(t) with Horner's scheme in t^2, then multiply by t^n */
        term = 0;
        for (k = 0; k <= n; ++k) {
            term *= t2;
            term += tsfc_bessel_iv_ufactors[n][k];
        }
        for (k = 1; k < n; k += 2) {
            term *= t2;
        }
        if (n % 2 == 1) {
            term *= t;
        }

        term /= divisor;

        /* Check convergence; u_k(t) itself can vanish, so wait for two small terms */
        small = fabs(term) < TSFC_BESSEL_MACHEP;
        if (small && prev_small) {
            break;
        }
        prev_small = small;

        /* Sum terms */
        i_sum += term;
        k_sum += (n % 2 == 0) ? term : -term;

        divisor *= v;
    }

    if (k_value != NULL) {
        /* symmetric in v */
        *k_value = k_prefactor * k_sum;
    }

    i_sum *= i_scale;

    if (i_value != NULL) {
        if (sign == 1) {
            *i_value = i_prefactor * i_sum;
        } else {
            /* (AMS 9.6.2) */
            *i_value = (i_prefactor * i_sum + (2 / TSFC_BESSEL_PI) * tsfc_bessel_sinpi(v) * k_prefactor * k_sum);
        }
    }
}

/* Calculate K(v, x) and K(v+1, x) by method analogous to
 * Temme, Journal of Computational Physics, vol 21, 343 (1976) */
static inline int tsfc_bessel_temme_ik_series(double v, double x, double *K, double *K1)
{
    double f, h, p, q, coef, sum, sum1, tolerance;
    double a, b, c, d, sigma, gamma1, gamma2;
    unsigned long k;
    double gp;
    double gm;

    /* |x| <= 2, Temme series converge rapidly
     * |x| > 2, the larger the |x|, the slower the convergence */
    gp = tgamma(v + 1) - 1;
    gm = tgamma(-v + 1) - 1;

    a = log(x / 2);
    b = exp(v * a);
    sigma = -a * v;
    c = fabs(v) < TSFC_BESSEL_MACHEP ? 1 : tsfc_bessel_sinpi(v) / (v * TSFC_BESSEL_PI);
    d = fabs(sigma) < TSFC_BESSEL_MACHEP ? 1 : sinh(sigma) / sigma;
    gamma1 = fabs(v) < TSFC_BESSEL_MACHEP ? -TSFC_BESSEL_EULER : (0.5 / v) * (gp - gm) * c;
    gamma2 = (2 + gp + gm) * c / 2;

    /* initial values */
    p = (gp + 1) / (2 * b);
    q = (1 + gm) * b / 2;
    f = (cosh(sigma) * gamma1 + d * (-a) * gamma2) / c;
    h = p;
    coef = 1;
    sum = coef * f;
    sum1 = coef * h;

    /* series summation */
    tolerance = TSFC_BESSEL_MACHEP;
    for (k = 1; k < TSFC_BESSEL_MAXITER; k++) {
        f = (k * f + p + q) / (k * k - v * v);
        p /= k - v;
        q /= k + v;
        h = p - k * f;
        coef *= x * x / (4 * k);
        sum += coef * f;
        sum1 += coef * h;
        if (fabs(coef * f) < fabs(sum) * tolerance) {
            break;
        }
    }

    *K = sum;
    *K1 = 2 * sum1 / x;
    return 0;
}

/* Evaluate continued fraction fv = I_(v+1) / I_v, derived from
 * Abramowitz and Stegun, Handbook of Mathematical Functions, 1972, 9.1.73 */
static inline int tsfc_bessel_CF1_ik(double v, double x, double *fv)
{
    double C, D, f, a, b, delta, tiny, tolerance;
    unsigned long k;

    /* modified Lentz's method, see
     * Lentz, Applied Optics, vol 15, 668 (1976) */
    tolerance = 2 * TSFC_BESSEL_MACHEP;
    tiny = 1 / sqrt(1.7976931348623157e308);
    C = f = tiny; /* b0 = 0, replace with tiny */
    D = 0;
    for (k = 1; k < TSFC_BESSEL_MAXITER; k++) {
        a = 1;
        b = 2 * (v + k) / x;
        C = b + a / C;
        D = b + a * D;
        if (C == 0) {
            C = tiny;
        }
        if (D == 0) {
            D = tiny;
        }
        D = 1 / D;
        delta = C * D;
        f *= delta;
        if (fabs(delta - 1) <= tolerance) {
            break;
        }
    }

    *fv = f;
    return 0;
}

/* Calculate K(v, x) and K(v+1, x) by evaluating continued fraction
 * z1 / z0 = U(v+1.5, 2v+1, 2x) / U(v+0.5, 2v+1, 2x), see
 * Thompson and Barnett, Computer Physics Communications, vol 47, 245 (1987) */
static inline int tsfc_bessel_CF2_ik(double v, double x, double *Kv, double *Kv1)
{
    double S, C, Q, D, f, a, b, q, delta, tolerance, current, prev;
    unsigned long k;

    /* Steed's algorithm, see Thompson and Barnett,
     * Journal of Computational Physics, vol 64, 490 (1986) */
    tolerance = TSFC_BESSEL_MACHEP;
    a = v * v - 0.25;
    b = 2 * (x + 1);                            /* b1 */
    D = 1 / b;                                  /* D1 = 1 / b1 */
    f = delta = D;                              /* f1 = delta1 = D1, coincidence */
    prev = 0;                                   /* q0 */
    current = 1;                                /* q1 */
    Q = C = -a;                                 /* Q1 = C1 because q1 = 1 */
    S = 1 + Q * delta;                          /* S1 */
    for (k = 2; k < TSFC_BESSEL_MAXITER; k++) { /* starting from 2 */
        /* continued fraction f = z1 / z0 */
        a -= 2 * (k - 1);
        b += 2;
        D = 1 / (b + a * D);
        delta *= b * D - 1;
        f += delta;

        /* series summation S = 1 + \sum_{n=1}^{\infty} C_n * z_n / z_0 */
        q = (prev - (b - 2) * current) / a;
        prev = current;
        current = q; /* forward recurrence for q */
        C *= -a / k;
        Q += C * q;
        S += Q * delta;

        /* S converges slower than f */
        if (fabs(Q * delta) < fabs(S) * tolerance) {
            break;
        }
    }

    *Kv = sqrt(TSFC_BESSEL_PI / (2 * x)) * exp(-x) / S;
    *Kv1 = *Kv * (0.5 + v + x + (v * v - 0.25) * f) / x;
    return 0;
}

/* Compute I(v, x) and K(v, x) simultaneously by Temme's method, see
 * Temme, Journal of Computational Physics, vol 19, 324 (1975).
 * Pass NULL for a value that is not needed. */
static inline void tsfc_bessel_ikv_temme(double v, double x, double *Iv_p, double *Kv_p)
{
    /* Kv1 = K_(v+1), fv = I_(v+1) / I_v */
    /* Ku1 = K_(u+1), fu = I_(u+1) / I_u */
    double u, Iv, Kv, Kv1, Ku, Ku1, fv;
    double W, current, prev, next;
    int reflect = 0;
    unsigned n, k;
    int need_i = Iv_p != NULL;
    int need_k = Kv_p != NULL;

    if (v < 0) {
        reflect = 1;
        v = -v; /* v is non-negative from here */
        need_k = 1;
    }
    n = round(v);
    u = v - n; /* -1/2 <= u < 1/2 */

    if (x < 0) {
        if (Iv_p != NULL) {
            *Iv_p = NAN;
        }
        if (Kv_p != NULL) {
            *Kv_p = NAN;
        }
        return;
    }
    if (x == 0) {
        Iv = (v == 0) ? 1 : 0;
        if (need_k) {
            Kv = INFINITY;
        } else {
            Kv = NAN; /* any value will do */
        }

        if (reflect && need_i) {
            double z = (u + n % 2);

            Iv = tsfc_bessel_sinpi(z) == 0 ? Iv : INFINITY;
        }

        if (Iv_p != NULL) {
            *Iv_p = Iv;
        }
        if (Kv_p != NULL) {
            *Kv_p = Kv;
        }
        return;
    }
    /* x is positive until reflection */
    W = 1 / x; /* Wronskian */
    if (x <= 2) {
        tsfc_bessel_temme_ik_series(u, x, &Ku, &Ku1); /* Temme series */
    } else {
        tsfc_bessel_CF2_ik(u, x, &Ku, &Ku1); /* continued fraction CF2_ik */
    }
    prev = Ku;
    current = Ku1;
    for (k = 1; k <= n; k++) { /* forward recurrence for K */
        next = 2 * (u + k) * current / x + prev;
        prev = current;
        current = next;
    }
    Kv = prev;
    Kv1 = current;
    if (need_i) {
        double lim = (4 * v * v + 10) / (8 * x);

        lim *= lim;
        lim *= lim;
        lim /= 24;
        if ((lim < TSFC_BESSEL_MACHEP * 10) && (x > 100)) {
            /* x is huge compared to v, CF1 may be very slow to converge so
             * use asymptotic expansion for large x case instead. */
            Iv = tsfc_bessel_iv_asymptotic(v, x);
        } else {
            tsfc_bessel_CF1_ik(v, x, &fv); /* continued fraction CF1_ik */
            Iv = W / (Kv * fv + Kv1);      /* Wronskian relation */
        }
    } else {
        Iv = NAN; /* any value will do */
    }

    if (reflect) {
        double z = (u + n % 2);

        if (Iv_p != NULL) {
            *Iv_p = Iv + (2 / TSFC_BESSEL_PI) * tsfc_bessel_sinpi(z) * Kv; /* reflection formula */
        }
        if (Kv_p != NULL) {
            *Kv_p = Kv;
        }
    } else {
        if (Iv_p != NULL) {
            *Iv_p = Iv;
        }
        if (Kv_p != NULL) {
            *Kv_p = Kv;
        }
    }
}

static inline __attribute__((unused)) double tsfc_cyl_bessel_i(double v, double x)
{
    int sign;
    double t, ax, res;

    if (isnan(v) || isnan(x)) {
        return NAN;
    }

    /* If v is a negative integer, invoke symmetry */
    t = floor(v);
    if (v < 0.0) {
        if (t == v) {
            v = -v; /* symmetry */
            t = -t;
        }
    }
    /* If x is negative, require v to be an integer */
    sign = 1;
    if (x < 0.0) {
        if (t != v) {
            return NAN;
        }
        if (v != 2.0 * floor(v / 2.0)) {
            sign = -1;
        }
    }

    /* Avoid logarithm singularity */
    if (x == 0.0) {
        if (v == 0.0) {
            return 1.0;
        }
        if (v < 0.0) {
            return INFINITY;
        } else {
            return 0.0;
        }
    }

    ax = fabs(x);
    if (fabs(v) > 50) {
        /* Uniform asymptotic expansion for large orders. */
        tsfc_bessel_ikv_asymptotic_uniform(v, ax, &res, NULL);
    } else {
        /* Check for tiny x to avoid Wronskian overflow in ikv_temme */
        if (ax * ax < fabs(v + 1.0) * TSFC_BESSEL_MACHEP) {
            res = pow(0.5 * ax, v) * tsfc_bessel_rgamma(v + 1.0);
        } else {
            /* Otherwise: Temme's method */
            tsfc_bessel_ikv_temme(v, ax, &res, NULL);
        }
    }
    res *= sign;
    return res;
}

static inline __attribute__((unused)) double tsfc_cyl_bessel_k(double v, double x)
{
    double res;

    if (isnan(v) || isnan(x)) {
        return NAN;
    }
    if (x < 0.0) {
        return NAN;
    }
    if (x == 0.0) {
        return INFINITY;
    }
    /* K_v = K_{-v}, also for non-integer v */
    tsfc_bessel_ikv_temme(fabs(v), x, NULL, &res);
    return res;
}
