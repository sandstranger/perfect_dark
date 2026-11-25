#include <ultra64.h>
#include "constants.h"
#include "bss.h"
#include "data.h"
#include "types.h"

f32 floorf(f32 value)
{
	f32 fvalue;

	// (from 2^23 on a float is a whole number - and beyond the s32 range the conversion below was undefined; it also
	// serves the port's C++ std::floor. NaN stays NaN.)
	if (!(value > -8388608.0f && value < 8388608.0f)) {
		return value;
	}

	if (value >= 0) {
		return (s32)value;
	}

	fvalue = (s32)value;

	if (value == fvalue) {
		return fvalue;
	}

	return fvalue - 1;
}

s32 floortoint(f32 value)
{
	s32 ivalue;

	if (value >= 0) {
		return value;
	}

	ivalue = value;

	if (value == ivalue) {
		return ivalue;
	}

	return ivalue - 1;
}
