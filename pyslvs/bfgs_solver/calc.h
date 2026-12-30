#ifndef CLAC_H
#define CLAC_H

/*
 *  Created on: July 24, 2019
 *  Author: KmolYuan
 */

#include "solve.h"

enum {
    // Geometric Constraint types
    POINT_ON_POINT,
    POINT_ON_LINE,
    INTERNAL_ANGLE,
    P2P_DISTANCE,
    LINE_INTERNAL_ANGLE,
    POINT_ON_LINK,
};

double calc(Constraint *, size_t);

/// The longest link, used to compare angles with lengths.
double length_scale(Constraint *, size_t);

/// Write the true error of one constraint and return the number of values.
/// Every value is a length: an angle is multiplied by the scale.
size_t residual(Constraint *, double scale, double *);

#endif  // CLAC_H
