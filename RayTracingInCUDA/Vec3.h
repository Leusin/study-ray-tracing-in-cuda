#ifndef VEC3_H
#define VEC3_H

#include <iostream>
#include "cuda_runtime.h"


class Vector3
{
    friend std::ostream &operator<<(std::ostream &out, const Vector3 &v);
    friend Vector3 operator+(const Vector3 &u, const Vector3 &v);
    friend Vector3 operator-(const Vector3 &u, const Vector3 &v);
    friend Vector3 operator*(const Vector3 &u, const Vector3 &v);
    friend Vector3 operator*(double t, const Vector3 &v);

    friend double Dot(const Vector3 &u, const Vector3 &v);
    friend Vector3 Cross(const Vector3 &u, const Vector3 &v);

public:
    __host__ __device__ Vector3() : mElements{0, 0, 0} {}
    __host__ __device__ Vector3(double e0, double e1, double e2) : mElements{e0, e1, e2} {}

    __host__ __device__ double X() const { return mElements[0]; }
    __host__ __device__ double Y() const { return mElements[1]; }
    __host__ __device__ double Z() const { return mElements[2]; }

    __host__ __device__ Vector3 operator-() const { return Vector3(-mElements[0], -mElements[1], -mElements[2]); }
    __host__ __device__ double operator[](int i) const { return mElements[i]; }
    __host__ __device__ double &operator[](int i) { return mElements[i]; }

    __host__ __device__ Vector3 &operator+=(const Vector3 &v)
    {
        mElements[0] += v.mElements[0];
        mElements[1] += v.mElements[1];
        mElements[2] += v.mElements[2];
        return *this;
    }

    __host__ __device__ Vector3 &operator*=(double t)
    {
        mElements[0] *= t;
        mElements[1] *= t;
        mElements[2] *= t;
        return *this;
    }

    __host__ __device__ Vector3 &operator/=(double t)
    {
        return *this *= 1 / t;
    }

    __host__ __device__ double Length() const
    {
        return sqrt(LengthSquared());
    }

    __host__ __device__ double LengthSquared() const
    {
        return mElements[0] * mElements[0] + mElements[1] * mElements[1] + mElements[2] * mElements[2];
    }

    __host__ __device__ bool NearZero() const
    {
        auto threshold = 1e-8;

        return (fabs(mElements[0]) < threshold) && (fabs(mElements[1]) < threshold) && (fabs(mElements[2]) < threshold);
    }

private:
    double mElements[3] = {};
};
typedef Vector3 Vec3;

// 기하학적 명시를 위해 사용합니다.
using Point3 = Vector3;
using Color = Vector3;

__host__ __device__ inline std::ostream &operator<<(std::ostream &out, const Vector3 &v)
{
    return out << v.mElements[0] << ' ' << v.mElements[1] << ' ' << v.mElements[2];
}

__host__ __device__ inline Vector3 operator+(const Vector3 &u, const Vector3 &v)
{
    return Vector3(u.mElements[0] + v.mElements[0], u.mElements[1] + v.mElements[1], u.mElements[2] + v.mElements[2]);
}

__host__ __device__ inline Vector3 operator-(const Vector3 &u, const Vector3 &v)
{
    return Vector3(u.mElements[0] - v.mElements[0], u.mElements[1] - v.mElements[1], u.mElements[2] - v.mElements[2]);
}

__host__ __device__ inline Vector3 operator*(const Vector3 &u, const Vector3 &v)
{
    return Vector3(u.mElements[0] * v.mElements[0], u.mElements[1] * v.mElements[1], u.mElements[2] * v.mElements[2]);
}

__host__ __device__ inline Vector3 operator*(double t, const Vector3 &v)
{
    return Vector3(t * v.mElements[0], t * v.mElements[1], t * v.mElements[2]);
}

__host__ __device__ inline Vector3 operator*(const Vector3 &v, double t)
{
    return t * v;
}

__host__ __device__ inline Vector3 operator/(const Vector3 &v, double t)
{
    return (1 / t) * v;
}

__host__ __device__ inline double Dot(const Vector3 &u, const Vector3 &v)
{
    return u.mElements[0] * v.mElements[0] + u.mElements[1] * v.mElements[1] + u.mElements[2] * v.mElements[2];
}

__host__ __device__ inline Vector3 Cross(const Vector3 &u, const Vector3 &v)
{
    return Vector3(u.mElements[1] * v.mElements[2] - u.mElements[2] * v.mElements[1], u.mElements[2] * v.mElements[0] - u.mElements[0] * v.mElements[2], u.mElements[0] * v.mElements[1] - u.mElements[1] * v.mElements[0]);
}

__host__ __device__ inline Vector3 UnitVector(const Vector3 &v)
{
    return v / v.Length();
}

__host__ __device__ inline Vec3 Reflect(const Vec3& v, const Vec3& n)
{
    // v + 2 b
    return v - 2.0 * Dot(v, n) * n;
}

/// @brief 정규화된 입사 광선의 굴절 방향을 계산한다.
/// @param uv 입사 광선 방향
/// @param n 입사 광선의 반대 쪽을 향하는 법선
/// @param etaInOverEtaOut 입사 매질 굴절률 / 출사 매질 굴절률
/// @return 정규화된 굴절 광선 방향
__host__ __device__ inline Vec3 Refract(const Vec3& uv, const Vec3& n, double etaInOverEtaOut)
{
    const double cosTheta = fmin(Dot(-uv, n), 1.0);

    // n 에 수직인 성분
    const auto refractPerpendicular = etaInOverEtaOut * (uv + cosTheta * n);

    // n 과 평행한 성분
    const auto refractParallel = -sqrt(fabs(1.0 - refractPerpendicular.LengthSquared())) * n;

    return refractPerpendicular + refractParallel;
}

#endif