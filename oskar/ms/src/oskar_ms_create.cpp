/*
 * Copyright (c) 2011-2025, The OSKAR Developers.
 * See the LICENSE file at the top-level directory of this distribution.
 */

#include "ms/oskar_measurement_set.h"
#include "ms/private_ms.h"

#include <tables/Tables.h>
#include <casa/Arrays/Vector.h>

#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <sstream>

using namespace casacore;

static void oskar_ms_add_band(oskar_MeasurementSet* p, int pol_id,
        unsigned int num_channels, double ref_freq,
        const Vector<double>& chan_freqs,
        const Vector<double>& chan_widths);
static void oskar_ms_add_pol(oskar_MeasurementSet* p, unsigned int num_pols);

static void add_column_metadata(TableDesc& desc, const std::string& column,
    int num_dim, const std::string& unit, std::string type = "",
    std::string ref = "")
{
    Array<std::string> units(IPosition(1, num_dim), unit);
    desc.rwColumnDesc(column).rwKeywordSet().define("QuantumUnits", units);
    if (type.empty()) return;
    RecordDesc rec_desc;
    rec_desc.addField("type", TpString);
    rec_desc.addField("Ref", TpString);
    Record rec(rec_desc);
    rec.define("type", type);
    rec.define("Ref", ref);
    desc.rwColumnDesc(column).rwKeywordSet().defineRecord("MEASINFO", rec);
}

static void add_column_frequency(TableDesc& desc, const std::string& column)
{
    Array<std::string> units(IPosition(1, 1), std::string("Hz"));
    desc.rwColumnDesc(column).rwKeywordSet().define("QuantumUnits", units);
    RecordDesc rec_desc;
    rec_desc.addField("type", TpString);
    rec_desc.addField("VarRefCol", TpString);
    rec_desc.addField("TabRefTypes", TpArrayString);
    rec_desc.addField("TabRefCodes", TpArrayUInt);
    Array<std::string> types(IPosition(1, 10));
    Array<unsigned int> codes(IPosition(1, 10));
    codes[0] = 0; codes[1] = 1; codes[2] = 2; codes[3] = 3;
    codes[4] = 4; codes[5] = 5; codes[6] = 6; codes[7] = 7;
    codes[8] = 8; codes[9] = 64;
    types[0] = "REST"; types[1] = "LSRK"; types[2] = "LSRD"; types[3] = "BARY";
    types[4] = "GEO";  types[5] = "TOPO"; types[6] = "GALACTO";
    types[7] = "LGROUP"; types[8] = "CMB"; types[9] = "Undefined";
    Record rec(rec_desc);
    rec.define("type", "frequency");
    rec.define("VarRefCol", "MEAS_FREQ_REF");
    rec.define("TabRefTypes", types);
    rec.define("TabRefCodes", codes);
    desc.rwColumnDesc(column).rwKeywordSet().defineRecord("MEASINFO", rec);
}

void oskar_ms_bind_refs(oskar_MeasurementSet* p)
{
    p->msmc.antenna1.attach(*(p->ms), "ANTENNA1");
    p->msmc.antenna2.attach(*(p->ms), "ANTENNA2");
    p->msmc.sigma.attach(*(p->ms), "SIGMA");
    p->msmc.weight.attach(*(p->ms), "WEIGHT");
    p->msmc.exposure.attach(*(p->ms), "EXPOSURE");
    p->msmc.interval.attach(*(p->ms), "INTERVAL");
    p->msmc.time.attach(*(p->ms), "TIME");
    p->msmc.timeCentroid.attach(*(p->ms), "TIME_CENTROID");
    p->msmc.uvw.attach(*(p->ms), "UVW");
    p->msmc.data.attach(*(p->ms), "DATA");
}

static void create_table_antenna(oskar_MeasurementSet* p)
{
    TableDesc desc;
    desc.addColumn(ArrayColumnDesc<double>(
            "OFFSET",
            "Axes offset of mount to FEED REFERENCE point", IPosition(1, 3)));
    desc.addColumn(ArrayColumnDesc<double>(
            "POSITION",
            "Antenna X,Y,Z phase reference position", IPosition(1, 3)));
    desc.addColumn(ScalarColumnDesc<std::string>(
            "TYPE", "Antenna type (e.g. SPACE-BASED)"));
    desc.addColumn(ScalarColumnDesc<double>(
            "DISH_DIAMETER", "Physical diameter of dish"));
    desc.addColumn(ScalarColumnDesc<bool>("FLAG_ROW", "Flag for this row"));
    desc.addColumn(ScalarColumnDesc<std::string>(
            "MOUNT", "Mount type e.g. alt-az, equatorial, etc."));
    desc.addColumn(ScalarColumnDesc<std::string>(
            "NAME", "Antenna name, e.g. VLA22, CA03"));
    desc.addColumn(ScalarColumnDesc<std::string>(
            "STATION", "Station (antenna pad) name"));
    add_column_metadata(desc, "OFFSET", 3, "m", "position", "ITRF");
    add_column_metadata(desc, "POSITION", 3, "m", "position", "ITRF");
    add_column_metadata(desc, "DISH_DIAMETER", 1, "m", "", "");
    SetupNewTable tab(p->ms->tableName() + "/ANTENNA", desc, Table::New);
    p->ms->rwKeywordSet().defineTable("ANTENNA", Table(tab));
}

static void create_table_data_desc(oskar_MeasurementSet* p)
{
    TableDesc desc;
    desc.addColumn(ScalarColumnDesc<bool>("FLAG_ROW", "Flag this row"));
    desc.addColumn(ScalarColumnDesc<int>(
            "POLARIZATION_ID", "Pointer to polarization table"));
    desc.addColumn(ScalarColumnDesc<int>(
            "SPECTRAL_WINDOW_ID", "Pointer to spectralwindow table"));
    SetupNewTable tab(p->ms->tableName() + "/DATA_DESCRIPTION", desc, Table::New);
    p->ms->rwKeywordSet().defineTable("DATA_DESCRIPTION", Table(tab));
}

static void create_table_feed(oskar_MeasurementSet* p)
{
    TableDesc desc;
    desc.addColumn(ArrayColumnDesc<double>(
            "POSITION", "Position of feed relative to feed reference position",
            IPosition(1, 3)));
    desc.addColumn(ArrayColumnDesc<double>(
            "BEAM_OFFSET",
            "Beam position offset (on sky but in antenna reference frame)"));
    desc.addColumn(ArrayColumnDesc<std::string>(
            "POLARIZATION_TYPE",
            "Type of polarization to which a given RECEPTOR responds"));
    desc.addColumn(ArrayColumnDesc<Complex>(
            "POL_RESPONSE", "D-matrix i.e. leakage between two receptors"));
    desc.addColumn(ArrayColumnDesc<double>(
            "RECEPTOR_ANGLE", "The reference angle for polarization"));
    desc.addColumn(ScalarColumnDesc<int>(
            "ANTENNA_ID", "ID of antenna in this array"));
    desc.addColumn(ScalarColumnDesc<int>("BEAM_ID", "Id for BEAM model"));
    desc.addColumn(ScalarColumnDesc<int>("FEED_ID", "Feed id"));
    desc.addColumn(ScalarColumnDesc<double>(
            "INTERVAL",
            "Interval for which this set of parameters is accurate"));
    desc.addColumn(ScalarColumnDesc<int>(
            "NUM_RECEPTORS",
            "Number of receptors on this feed (probably 1 or 2)"));
    desc.addColumn(ScalarColumnDesc<int>(
            "SPECTRAL_WINDOW_ID", "ID for this spectral window setup"));
    desc.addColumn(ScalarColumnDesc<double>(
            "TIME",
            "Midpoint of time for which this set of parameters is accurate"));
    add_column_metadata(desc, "POSITION", 3, "m", "position", "ITRF");
    add_column_metadata(desc, "BEAM_OFFSET", 2, "rad", "direction", "J2000");
    add_column_metadata(desc, "RECEPTOR_ANGLE", 1, "rad", "", "");
    add_column_metadata(desc, "INTERVAL", 1, "s", "", "");
    add_column_metadata(desc, "TIME", 1, "s", "epoch", "UTC");
    SetupNewTable tab(p->ms->tableName() + "/FEED", desc, Table::New);
    p->ms->rwKeywordSet().defineTable("FEED", Table(tab));
}

static void create_table_flag_cmd(oskar_MeasurementSet* p)
{
    TableDesc desc;
    desc.addColumn(ScalarColumnDesc<bool>(
            "APPLIED", "True if flag has been applied to main table"));
    desc.addColumn(ScalarColumnDesc<std::string>(
            "COMMAND", "Flagging command"));
    desc.addColumn(ScalarColumnDesc<double>(
            "INTERVAL", "Time interval for which this flag is valid"));
    desc.addColumn(ScalarColumnDesc<int>(
            "LEVEL", "Flag level - revision level "));
    desc.addColumn(ScalarColumnDesc<std::string>(
            "REASON", "Flag reason"));
    desc.addColumn(ScalarColumnDesc<int>(
            "SEVERITY", "Severity code (0-10) "));
    desc.addColumn(ScalarColumnDesc<double>(
            "TIME", "Midpoint of interval for which this flag is valid"));
    desc.addColumn(ScalarColumnDesc<std::string>(
            "TYPE", "Type of flag (FLAG or UNFLAG)"));
    add_column_metadata(desc, "INTERVAL", 1, "s", "", "");
    add_column_metadata(desc, "TIME", 1, "s", "epoch", "UTC");
    SetupNewTable tab(p->ms->tableName() + "/FLAG_CMD", desc, Table::New);
    p->ms->rwKeywordSet().defineTable("FLAG_CMD", Table(tab));
}

static void create_table_field(oskar_MeasurementSet* p)
{
    TableDesc desc;
    desc.addColumn(ArrayColumnDesc<double>(
            "DELAY_DIR",
            "Direction of delay center (e.g. RA, DEC) as polynomial in time.",
            2));
    desc.addColumn(ArrayColumnDesc<double>(
            "PHASE_DIR",
            "Direction of phase center (e.g. RA, DEC) as polynomial in time.",
            2));
    desc.addColumn(ArrayColumnDesc<double>(
            "REFERENCE_DIR",
            "Direction of REFERENCE center (e.g. RA, DEC) as polynomial in time.",
            2));
    desc.addColumn(ScalarColumnDesc<std::string>(
            "CODE",
            "Special characteristics of field, e.g. Bandpass calibrator"));
    desc.addColumn(ScalarColumnDesc<bool>("FLAG_ROW", "Row Flag"));
    desc.addColumn(ScalarColumnDesc<std::string>("NAME", "Name of this field"));
    desc.addColumn(ScalarColumnDesc<int>(
            "NUM_POLY", "Polynomial order of _DIR columns"));
    desc.addColumn(ScalarColumnDesc<int>("SOURCE_ID", "Source id"));
    desc.addColumn(ScalarColumnDesc<double>(
            "TIME", "Time origin for direction and rate"));
    add_column_metadata(desc, "DELAY_DIR", 2, "rad", "direction", "J2000");
    add_column_metadata(desc, "PHASE_DIR", 2, "rad", "direction", "J2000");
    add_column_metadata(desc, "REFERENCE_DIR", 2, "rad", "direction", "J2000");
    add_column_metadata(desc, "TIME", 1, "s", "epoch", "UTC");
    SetupNewTable tab(p->ms->tableName() + "/FIELD", desc, Table::New);
    p->ms->rwKeywordSet().defineTable("FIELD", Table(tab));
}

static void create_table_history(oskar_MeasurementSet* p)
{
    TableDesc desc;
    desc.addColumn(ArrayColumnDesc<std::string>(
            "APP_PARAMS", "Application parameters"));
    desc.addColumn(ArrayColumnDesc<std::string>(
            "CLI_COMMAND", "CLI command sequence"));
    desc.addColumn(ScalarColumnDesc<std::string>("APPLICATION", "Application name"));
    desc.addColumn(ScalarColumnDesc<std::string>("MESSAGE", "Log message"));
    desc.addColumn(ScalarColumnDesc<int>("OBJECT_ID", "Originating ObjectID"));
    desc.addColumn(ScalarColumnDesc<int>(
            "OBSERVATION_ID", "Observation id (index in OBSERVATION table)"));
    desc.addColumn(ScalarColumnDesc<std::string>(
            "ORIGIN", "(Source code) origin from which message originated"));
    desc.addColumn(ScalarColumnDesc<std::string>("PRIORITY", "Message priority"));
    desc.addColumn(ScalarColumnDesc<double>("TIME", "Timestamp of message"));
    add_column_metadata(desc, "TIME", 1, "s", "epoch", "UTC");
    SetupNewTable tab(p->ms->tableName() + "/HISTORY", desc, Table::New);
    p->ms->rwKeywordSet().defineTable("HISTORY", Table(tab));
}

static void create_table_observation(oskar_MeasurementSet* p)
{
    TableDesc desc;
    desc.addColumn(ArrayColumnDesc<double>(
            "TIME_RANGE", "Start and end of observation", IPosition(1, 2)));
    desc.addColumn(ArrayColumnDesc<std::string>("LOG", "Observing log"));
    desc.addColumn(ArrayColumnDesc<std::string>("SCHEDULE", "Observing schedule"));
    desc.addColumn(ScalarColumnDesc<bool>("FLAG_ROW", "Row flag"));
    desc.addColumn(ScalarColumnDesc<std::string>("OBSERVER", "Name of observer(s)"));
    desc.addColumn(ScalarColumnDesc<std::string>(
            "PROJECT", "Project identification string"));
    desc.addColumn(ScalarColumnDesc<double>(
            "RELEASE_DATE", "Release date when data becomes public"));
    desc.addColumn(ScalarColumnDesc<std::string>(
            "SCHEDULE_TYPE", "Observing schedule type"));
    desc.addColumn(ScalarColumnDesc<std::string>(
            "TELESCOPE_NAME", "Telescope Name (e.g. WSRT, VLBA)"));
    desc.addColumn(ArrayColumnDesc<double>(
            "ARRAY_CENTER", "Reference position for array", IPosition(1, 3)));
    add_column_metadata(desc, "TIME_RANGE", 1, "s", "epoch", "UTC");
    add_column_metadata(desc, "RELEASE_DATE", 1, "s", "epoch", "UTC");
    add_column_metadata(desc, "ARRAY_CENTER", 3, "m", "position", "ITRF");
    SetupNewTable tab(p->ms->tableName() + "/OBSERVATION", desc, Table::New);
    p->ms->rwKeywordSet().defineTable("OBSERVATION", Table(tab));
}

static void create_table_phased_array(oskar_MeasurementSet* p)
{
    TableDesc desc;
    desc.addColumn(ScalarColumnDesc<int>("ANTENNA_ID", "Antenna ID"));
    desc.addColumn(ArrayColumnDesc<double>(
            "POSITION",
            "Position of antenna field", IPosition(1, 3)));
    desc.addColumn(ArrayColumnDesc<double>(
            "COORDINATE_AXES",
            "Local coordinate system", IPosition(2, 3, 3)));
    desc.addColumn(ArrayColumnDesc<double>(
            "ELEMENT_OFFSET", "Offset per element"));
    desc.addColumn(ArrayColumnDesc<bool>(
            "ELEMENT_FLAG", "Flag of elements in array"));
    add_column_metadata(desc, "POSITION", 3, "m", "position", "ITRF");
    add_column_metadata(desc, "ELEMENT_OFFSET", 3, "m", "position", "ITRF");
    SetupNewTable tab(p->ms->tableName() + "/PHASED_ARRAY", desc, Table::New);
    p->ms->rwKeywordSet().defineTable("PHASED_ARRAY", Table(tab));
}

static void create_table_pointing(oskar_MeasurementSet* p)
{
    TableDesc desc;
    desc.addColumn(ArrayColumnDesc<double>(
            "DIRECTION", "Antenna pointing direction as polynomial in time"));
    desc.addColumn(ScalarColumnDesc<int>("ANTENNA_ID", "Antenna Id"));
    desc.addColumn(ScalarColumnDesc<double>("INTERVAL", "Time interval"));
    desc.addColumn(ScalarColumnDesc<std::string>("NAME", "Pointing position name"));
    desc.addColumn(ScalarColumnDesc<int>("NUM_POLY", "Series order"));
    desc.addColumn(ArrayColumnDesc<double>(
            "TARGET", "target direction as polynomial in time"));
    desc.addColumn(ScalarColumnDesc<double>("TIME", "Time interval midpoint"));
    desc.addColumn(ScalarColumnDesc<double>(
            "TIME_ORIGIN", "Time origin for direction"));
    desc.addColumn(ScalarColumnDesc<bool>(
            "TRACKING", "Tracking flag - True if on position"));
    add_column_metadata(desc, "DIRECTION", 2, "rad", "direction", "J2000");
    add_column_metadata(desc, "TARGET", 2, "rad", "direction", "J2000");
    add_column_metadata(desc, "INTERVAL", 1, "s", "", "");
    add_column_metadata(desc, "TIME", 1, "s", "epoch", "UTC");
    add_column_metadata(desc, "TIME_ORIGIN", 1, "s", "epoch", "UTC");
    SetupNewTable tab(p->ms->tableName() + "/POINTING", desc, Table::New);
    p->ms->rwKeywordSet().defineTable("POINTING", Table(tab));
}

static void create_table_polarization(oskar_MeasurementSet* p)
{
    TableDesc desc;
    desc.addColumn(ArrayColumnDesc<int>(
            "CORR_TYPE",
            "The polarization type for each correlation product, as a Stokes enum."));
    desc.addColumn(ArrayColumnDesc<int>(
            "CORR_PRODUCT",
            "Indices describing receptors of feed going into correlation"));
    desc.addColumn(ScalarColumnDesc<bool>("FLAG_ROW", "Row flag"));
    desc.addColumn(ScalarColumnDesc<int>(
            "NUM_CORR", "Number of correlation products"));
    SetupNewTable tab(p->ms->tableName() + "/POLARIZATION", desc, Table::New);
    p->ms->rwKeywordSet().defineTable("POLARIZATION", Table(tab));
}

static void create_table_processor(oskar_MeasurementSet* p)
{
    TableDesc desc;
    desc.addColumn(ScalarColumnDesc<bool>("FLAG_ROW", "Row flag"));
    desc.addColumn(ScalarColumnDesc<int>("MODE_ID", "Processor mode id"));
    desc.addColumn(ScalarColumnDesc<std::string>("TYPE", "Processor type"));
    desc.addColumn(ScalarColumnDesc<int>("TYPE_ID", "Processor type id"));
    desc.addColumn(ScalarColumnDesc<std::string>("SUB_TYPE", "Processor sub type"));
    SetupNewTable tab(p->ms->tableName() + "/PROCESSOR", desc, Table::New);
    p->ms->rwKeywordSet().defineTable("PROCESSOR", Table(tab));
}

static void create_table_source(oskar_MeasurementSet* p)
{
    TableDesc desc;
    desc.addColumn(ArrayColumnDesc<double>(
            "DIRECTION", "Direction (e.g. RA, DEC).", IPosition(1, 2)));
    desc.addColumn(ArrayColumnDesc<double>("PROPER_MOTION", "Proper motion",
            IPosition(1, 2)));
    desc.addColumn(ScalarColumnDesc<int>(
            "CALIBRATION_GROUP",
            "Number of grouping for calibration purpose."));
    desc.addColumn(ScalarColumnDesc<std::string>(
            "CODE",
            "Special characteristics of source, e.g. Bandpass calibrator"));
    desc.addColumn(ScalarColumnDesc<double>("INTERVAL", "Time interval"));
    desc.addColumn(ScalarColumnDesc<std::string>(
            "NAME", "Name of source as given during observations"));
    desc.addColumn(ScalarColumnDesc<int>(
            "NUM_LINES", "Number of spectral lines"));
    desc.addColumn(ScalarColumnDesc<int>("SOURCE_ID", "Source id"));
    desc.addColumn(ScalarColumnDesc<int>(
            "SPECTRAL_WINDOW_ID", "ID for this spectral window setup"));
    desc.addColumn(ScalarColumnDesc<double>(
            "TIME",
            "Midpoint of time for which this set of parameters is accurate."));
    desc.addColumn(ArrayColumnDesc<double>(
            "REST_FREQUENCY", "Line rest frequency"));
    desc.addColumn(ArrayColumnDesc<double>(
            "POSITION", "Position (e.g. for solar system objects",
            IPosition(1, 3)));
    add_column_metadata(desc, "DIRECTION", 2, "rad", "direction", "J2000");
    add_column_metadata(desc, "PROPER_MOTION", 1, "rad/s", "", "");
    add_column_metadata(desc, "INTERVAL", 1, "s", "", "");
    add_column_metadata(desc, "TIME", 1, "s", "epoch", "UTC");
    add_column_metadata(desc, "REST_FREQUENCY", 1, "Hz", "frequency", "LSRK");
    add_column_metadata(desc, "POSITION", 3, "m", "position", "ITRF");
    SetupNewTable tab(p->ms->tableName() + "/SOURCE", desc, Table::New);
    p->ms->rwKeywordSet().defineTable("SOURCE", Table(tab));
}

static void create_table_spectral_window(oskar_MeasurementSet* p)
{
    TableDesc desc;
    desc.addColumn(ScalarColumnDesc<int>(
            "MEAS_FREQ_REF", "Frequency Measure reference"));
    desc.addColumn(ArrayColumnDesc<double>(
            "CHAN_FREQ",
            "Center frequencies for each channel in the data matrix"));
    desc.addColumn(ScalarColumnDesc<double>(
            "REF_FREQUENCY", "The reference frequency"));
    desc.addColumn(ArrayColumnDesc<double>(
            "CHAN_WIDTH", "Channel width for each channel"));
    desc.addColumn(ArrayColumnDesc<double>(
            "EFFECTIVE_BW", "Effective noise bandwidth of each channel"));
    desc.addColumn(ArrayColumnDesc<double>(
            "RESOLUTION", "The effective noise bandwidth for each channel"));
    desc.addColumn(ScalarColumnDesc<bool>("FLAG_ROW", "Row flag"));
    desc.addColumn(ScalarColumnDesc<int>("FREQ_GROUP", "Frequency group"));
    desc.addColumn(ScalarColumnDesc<std::string>(
            "FREQ_GROUP_NAME", "Frequency group name"));
    desc.addColumn(ScalarColumnDesc<int>(
            "IF_CONV_CHAIN", "The IF conversion chain number"));
    desc.addColumn(ScalarColumnDesc<std::string>("NAME", "Spectral window name"));
    desc.addColumn(ScalarColumnDesc<int>("NET_SIDEBAND", "Net sideband"));
    desc.addColumn(ScalarColumnDesc<int>(
            "NUM_CHAN", "Number of spectral channels"));
    desc.addColumn(ScalarColumnDesc<double>(
            "TOTAL_BANDWIDTH", "The total bandwidth for this window"));
    add_column_frequency(desc, "CHAN_FREQ");
    add_column_frequency(desc, "REF_FREQUENCY");
    add_column_metadata(desc, "CHAN_WIDTH", 1, "Hz", "", "");
    add_column_metadata(desc, "EFFECTIVE_BW", 1, "Hz", "", "");
    add_column_metadata(desc, "RESOLUTION", 1, "Hz", "", "");
    add_column_metadata(desc, "TOTAL_BANDWIDTH", 1, "Hz", "", "");
    SetupNewTable tab(p->ms->tableName() + "/SPECTRAL_WINDOW", desc, Table::New);
    p->ms->rwKeywordSet().defineTable("SPECTRAL_WINDOW", Table(tab));
}

static void create_table_state(oskar_MeasurementSet* p)
{
    TableDesc desc;
    desc.addColumn(ScalarColumnDesc<double>(
            "CAL", "Noise calibration temperature"));
    desc.addColumn(ScalarColumnDesc<bool>("FLAG_ROW", "Row flag"));
    desc.addColumn(ScalarColumnDesc<double>("LOAD", "Load temperature"));
    desc.addColumn(ScalarColumnDesc<std::string>(
            "OBS_MODE", "Observing mode, e.g., OFF_SPECTRUM"));
    desc.addColumn(ScalarColumnDesc<bool>(
            "REF", "True for a reference observation"));
    desc.addColumn(ScalarColumnDesc<bool>(
            "SIG", "True for a source observation"));
    desc.addColumn(ScalarColumnDesc<int>(
            "SUB_SCAN", "Sub scan number, relative to scan number"));
    add_column_metadata(desc, "CAL", 1, "K", "", "");
    add_column_metadata(desc, "LOAD", 1, "K", "", "");
    SetupNewTable tab(p->ms->tableName() + "/STATE", desc, Table::New);
    p->ms->rwKeywordSet().defineTable("STATE", Table(tab));
}

static void create_subtables(oskar_MeasurementSet* p)
{
    create_table_antenna(p);
    create_table_data_desc(p);
    create_table_feed(p);
    create_table_flag_cmd(p);
    create_table_field(p);
    create_table_history(p);
    create_table_observation(p);
    create_table_phased_array(p);
    create_table_pointing(p);
    create_table_polarization(p);
    create_table_processor(p);
    create_table_source(p);
    create_table_spectral_window(p);
    create_table_state(p);
}


oskar_MeasurementSet* oskar_ms_create(const char* file_name,
        const char* app_name, unsigned int num_stations,
        unsigned int num_channels, unsigned int num_pols, double freq_start_hz,
        double freq_inc_hz, int write_autocorr, int write_crosscorr)
{
    oskar_MeasurementSet* p = ((oskar_MeasurementSet*)
            calloc(1, sizeof(oskar_MeasurementSet))
    );
    p->casa_phase_convention = 1;

    // Build the main table descriptor.
    TableDesc desc;
    desc.rwKeywordSet().define("MS_VERSION", Float(2.0));
    desc.addColumn(ArrayColumnDesc<double>(
            "UVW", "Vector with uvw coordinates (in meters)", IPosition(1, 3)));
    desc.addColumn(ArrayColumnDesc<bool>(
            "FLAG", // (2D: pol, chan).
            "The data flags, array of bools with same shape as data", 2));
    desc.addColumn(ArrayColumnDesc<bool>(
            "FLAG_CATEGORY",
            "The flag category, NUM_CAT flags for each datum", 1));
    desc.addColumn(ArrayColumnDesc<float>(
            "WEIGHT", // (1D: pol).
            "Weight for each polarization spectrum", 1));
    desc.addColumn(ArrayColumnDesc<float>(
            "SIGMA", // (1D: pol).
            "Estimated rms noise for channel with unity bandpass response", 1));
    desc.addColumn(ScalarColumnDesc<int>(
            "ANTENNA1", "ID of first antenna in interferometer"));
    desc.addColumn(ScalarColumnDesc<int>(
            "ANTENNA2", "ID of second antenna in interferometer"));
    desc.addColumn(ScalarColumnDesc<int>(
            "ARRAY_ID", "ID of array or subarray"));
    desc.addColumn(ScalarColumnDesc<int>(
            "DATA_DESC_ID", "The data description table index"));
    desc.addColumn(ScalarColumnDesc<double>(
            "EXPOSURE", "The effective integration time"));
    desc.addColumn(ScalarColumnDesc<int>(
            "FEED1", "The feed index for ANTENNA1"));
    desc.addColumn(ScalarColumnDesc<int>(
            "FEED2", "The feed index for ANTENNA2"));
    desc.addColumn(ScalarColumnDesc<int>(
            "FIELD_ID", "Unique id for this pointing"));
    desc.addColumn(ScalarColumnDesc<bool>(
            "FLAG_ROW", "Row flag - flag all data in this row if True"));
    desc.addColumn(ScalarColumnDesc<double>(
            "INTERVAL", "The sampling interval"));
    desc.addColumn(ScalarColumnDesc<int>(
            "OBSERVATION_ID",
            "ID for this observation, index in OBSERVATION table"));
    desc.addColumn(ScalarColumnDesc<int>(
            "PROCESSOR_ID",
            "Id for backend processor, index in PROCESSOR table"));
    desc.addColumn(ScalarColumnDesc<int>(
            "SCAN_NUMBER", "Sequential scan number from on-line system"));
    desc.addColumn(ScalarColumnDesc<int>(
            "STATE_ID", "ID for this observing state"));
    desc.addColumn(ScalarColumnDesc<double>(
            "TIME", "Modified Julian Day")); // Comments here are required!
    desc.addColumn(ScalarColumnDesc<double>(
            "TIME_CENTROID", "Modified Julian Day"));
    desc.addColumn(ArrayColumnDesc<Complex>(
            "DATA", // (2D: pol, chan).
            "The data column", 2));

    // Add column metadata.
    add_column_metadata(desc, "UVW", 3, "m", "uvw", "ITRF");
    desc.rwColumnDesc("FLAG_CATEGORY").rwKeywordSet().define(
            "CATEGORY", Array<std::string>(IPosition(1, 0), std::string("")));
    add_column_metadata(desc, "EXPOSURE", 1, "s", "", "");
    add_column_metadata(desc, "INTERVAL", 1, "s", "", "");
    add_column_metadata(desc, "TIME", 1, "s", "epoch", "UTC");
    add_column_metadata(desc, "TIME_CENTROID", 1, "s", "epoch", "UTC");
    desc.rwColumnDesc("DATA").rwKeywordSet().define("UNIT", "Jy");

    // Define column shapes.
    IPosition dataShape(2, num_pols, num_channels);
    IPosition weightShape(1, num_pols);
    //desc.rwColumnDesc("FLAG_CATEGORY").setShape(IPosition(1, 3));
    desc.rwColumnDesc("DATA").setShape(dataShape);
    desc.rwColumnDesc("FLAG").setShape(dataShape);
    desc.rwColumnDesc("WEIGHT").setShape(weightShape);
    desc.rwColumnDesc("SIGMA").setShape(weightShape);
    Vector<std::string> tsmNames(1);
    tsmNames[0] = "DATA";
    desc.defineHypercolumn("TiledData", 3, tsmNames);
    tsmNames[0] = "FLAG";
    desc.defineHypercolumn("TiledFlag", 3, tsmNames);
    tsmNames[0] = "UVW";
    desc.defineHypercolumn("TiledUVW", 2, tsmNames);
    tsmNames[0] = "WEIGHT";
    desc.defineHypercolumn("TiledWeight", 2, tsmNames);
    tsmNames[0] = "SIGMA";
    desc.defineHypercolumn("TiledSigma", 2, tsmNames);
    try
    {
        unsigned int num_baselines = 0;

        if (write_autocorr && write_crosscorr)
        {
            num_baselines = num_stations * (num_stations + 1) / 2;
        }
        else if (!write_autocorr && write_crosscorr)
        {
            num_baselines = num_stations * (num_stations - 1) / 2;
        }
        else if (write_autocorr && !write_crosscorr)
        {
            num_baselines = num_stations;
        }
        else
        {
            oskar_ms_close(p);
            return 0;
        }

        SetupNewTable tab(file_name, desc, Table::New);

        // Create the default storage managers.
        IncrementalStMan incrStorageManager("ISMData");
        tab.bindAll(incrStorageManager);
        StandardStMan stdStorageManager("SSMData", 32768, 32768);
        tab.bindColumn("ANTENNA1", stdStorageManager);
        tab.bindColumn("ANTENNA2", stdStorageManager);

        // Work out suitable tile dimensions based on a tile size in bytes.
        size_t tile_size_bytes = 0;
        const size_t min_tile_size_bytes = 1 * 1024 * 1024; // 1 MiB.
        unsigned int tile_rows = 0;
        unsigned int tile_channels = 0;
        while (tile_size_bytes < min_tile_size_bytes)
        {
            if (tile_rows <= num_baselines || tile_channels >= num_channels)
            {
                tile_rows += num_baselines;
            }
            if (tile_channels < num_channels) tile_channels += 1;
            tile_size_bytes = (2 * sizeof(float) *
                    tile_rows * tile_channels * num_pols
            );
        }

        // Create tiled column storage manager for UVW column.
        IPosition uvwTileShape(2, 3, tile_rows);
        TiledColumnStMan uvwStorageManager("TiledUVW", uvwTileShape);
        tab.bindColumn("UVW", uvwStorageManager);

        // Create tiled column storage managers for WEIGHT and SIGMA columns.
        IPosition weightTileShape(2, num_pols, tile_rows);
        TiledColumnStMan weightStorageManager("TiledWeight", weightTileShape);
        tab.bindColumn("WEIGHT", weightStorageManager);
        IPosition sigmaTileShape(2, num_pols, tile_rows);
        TiledColumnStMan sigmaStorageManager("TiledSigma", sigmaTileShape);
        tab.bindColumn("SIGMA", sigmaStorageManager);

        // Create tiled column storage managers for DATA and FLAG columns.
        IPosition dataTileShape(3, num_pols, tile_channels, tile_rows);
        TiledColumnStMan dataStorageManager("TiledData", dataTileShape);
        tab.bindColumn("DATA", dataStorageManager);
        IPosition flagTileShape(3, num_pols, tile_channels, tile_rows);
        TiledColumnStMan flagStorageManager("TiledFlag", flagTileShape);
        tab.bindColumn("FLAG", flagStorageManager);

        // Create the main table and subtables.
        p->ms = new Table(tab, TableLock(TableLock::PermanentLocking));
        create_subtables(p);

        // Bind main table column references.
        oskar_ms_bind_refs(p);
        const size_t app_name_len = 1 + strlen(app_name);
        free(p->app_name);
        p->app_name = (char*) calloc(app_name_len, sizeof(char));
        if (p->app_name) memcpy(p->app_name, app_name, app_name_len);
    }
    catch (AipsError& e)
    {
        (void) fprintf(stderr, "Caught AipsError: %s\n", e.what());
        (void) fflush(stderr);
        oskar_ms_close(p);
        return 0;
    }
    catch (...)
    {
        (void) fprintf(stderr, "Unknown error creating Measurement Set!\n");
        oskar_ms_close(p);
        return 0;
    }

    // Add a row to the OBSERVATION subtable.
    const char* username = getenv("USERNAME");
    if (!username)
    {
        username = getenv("USER");
    }
    p->start_time = DBL_MAX;
    p->end_time = -DBL_MAX;
    Vector<std::string> corrSchedule(1);
    Vector<double> timeRangeVal(2, 0.0);
    Table obs(p->ms->tableName() + "/OBSERVATION", Table::Update);
    obs.addRow();
    ArrayColumn<std::string> schedule(obs, "SCHEDULE");
    ScalarColumn<std::string> project(obs, "PROJECT"), observer(obs, "OBSERVER");
    ScalarColumn<std::string> telescopeName(obs, "TELESCOPE_NAME");
    ArrayColumn<double> timeRange(obs, "TIME_RANGE");
    schedule.put(0, corrSchedule);
    project.put(0, "");
    observer.put(0, username ? username : "Unknown");
    telescopeName.put(0, app_name);
    timeRange.put(0, timeRangeVal);
    oskar_ms_set_time_range(p);

    // Add polarisation ID.
    oskar_ms_add_pol(p, num_pols);

    // Add a dummy field to size the FIELD table.
    oskar_ms_set_phase_centre(p, 0, 0.0, 0.0);

    // Set up the band.
    Vector<double> chan_widths(num_channels, freq_inc_hz);
    Vector<double> chan_freqs(num_channels);
    //double start = ref_freq - (num_channels - 1) * chan_width / 2.0;
    for (unsigned int c = 0; c < num_channels; ++c)
    {
        chan_freqs(c) = freq_start_hz + c * freq_inc_hz;
    }
    oskar_ms_add_band(p, 0, num_channels, freq_start_hz, chan_freqs, chan_widths);

    // Get a string containing the current system time.
    char time_str[80];
    time_t unix_time = 0;
    unix_time = std::time(NULL);
    (void) std::strftime(
            time_str, sizeof(time_str), "%Y-%m-%d, %H:%M:%S (%Z)",
            std::localtime(&unix_time)
    );

    // Add a row to the HISTORY subtable.
    const std::string msg = std::string("Measurement Set created at ") +
            std::string(time_str);
    oskar_ms_add_history(p, app_name, msg.c_str(), msg.size());

    // Set the private data.
    p->num_pols = num_pols;
    p->num_channels = num_channels;
    p->num_stations = num_stations;
    p->num_receptors = 2; // By default.
    p->freq_start_hz = freq_start_hz;
    p->freq_inc_hz = freq_inc_hz;

    // Fill the ANTENNA table.
    Vector<double> pos(3, 0.0), off(3, 0.0);
    Table antenna(p->ms->tableName() + "/ANTENNA", Table::Update);
    antenna.addRow(num_stations);
    ArrayColumn<double> position(antenna, "POSITION");
    ArrayColumn<double> offset(antenna, "OFFSET");
    ScalarColumn<std::string> mount(antenna, "MOUNT");
    ScalarColumn<std::string> name(antenna, "NAME"), station(antenna, "STATION");
    ScalarColumn<double> dishDiameter(antenna, "DISH_DIAMETER");
    ScalarColumn<bool> flagRow(antenna, "FLAG_ROW");
    for (unsigned int a = 0; a < num_stations; ++a)
    {
        std::ostringstream output;
        output << "s" << std::setw(4) << std::setfill('0') << a;
        const std::string label(output.str());
        offset.put(a, off);
        position.put(a, pos);
        mount.put(a, "FIXED");
        name.put(a, label);
        station.put(a, label);
        dishDiameter.put(a, 1);
        flagRow.put(a, false);
    }

    // Fill the FEED table.
    Matrix<double> feedOffset(2, p->num_receptors, 0.0);
    Matrix<Complex> feedResponse(p->num_receptors, p->num_receptors,
            Complex(0.0, 0.0));
    Vector<std::string> feedType(p->num_receptors);
    feedType(0) = "X";
    if (p->num_receptors > 1) feedType(1) = "Y";
    Vector<double> feedAngle(p->num_receptors, 0.0);
    Table feed(p->ms->tableName() + "/FEED", Table::Update);
    feed.addRow(num_stations);
    ScalarColumn<int> antennaId(feed, "ANTENNA_ID");
    ArrayColumn<double> beamOffset(feed, "BEAM_OFFSET");
    ArrayColumn<std::string> polarizationType(feed, "POLARIZATION_TYPE");
    ArrayColumn<Complex> polResponse(feed, "POL_RESPONSE");
    ArrayColumn<double> receptorAngle(feed, "RECEPTOR_ANGLE");
    ScalarColumn<int> numReceptors(feed, "NUM_RECEPTORS");
    for (unsigned int a = 0; a < num_stations; ++a)
    {
        antennaId.put(a, a);
        beamOffset.put(a, feedOffset);
        polarizationType.put(a, feedType);
        polResponse.put(a, feedResponse);
        receptorAngle.put(a, feedAngle);
        numReceptors.put(a, p->num_receptors);
    }

    // Add a row to the STATE subtable.
    {
        Table state(p->ms->tableName() + "/STATE", Table::Update);
        unsigned int row = state.nrow();
        state.addRow();
        ScalarColumn<double> cal(state, "CAL");
        ScalarColumn<bool> flagRow(state, "FLAG_ROW");
        ScalarColumn<double> load(state, "LOAD");
        ScalarColumn<std::string> obsMode(state, "OBS_MODE");
        ScalarColumn<bool> ref(state, "REF");
        ScalarColumn<bool> sig(state, "SIG");
        ScalarColumn<int> subScan(state, "SUB_SCAN");
        cal.put(row, 0.0);
        flagRow.put(row, false);
        load.put(row, 0.0);
        obsMode.put(row, "OBSERVE_TARGET#ON_SOURCE");
        ref.put(row, false);
        sig.put(row, true);
        subScan.put(row, 0);
    }
    return p;
}

void oskar_ms_add_band(oskar_MeasurementSet* p, int pol_id,
        unsigned int num_channels, double ref_freq,
        const Vector<double>& chan_freqs,
        const Vector<double>& chan_widths)
{
    if (!p->ms) return;
    unsigned int row = 0;

    // Add a row to the DATA_DESCRIPTION subtable.
    {
        Table dataDesc(p->ms->tableName() + "/DATA_DESCRIPTION", Table::Update);
        row = dataDesc.nrow();
        dataDesc.addRow();
        ScalarColumn<int> spectralWindowId(dataDesc, "SPECTRAL_WINDOW_ID");
        ScalarColumn<int> polarizationId(dataDesc, "POLARIZATION_ID");
        ScalarColumn<bool> flagRow(dataDesc, "FLAG_ROW");
        spectralWindowId.put(row, row);
        polarizationId.put(row, pol_id);
        flagRow.put(row, false);
    }

    // Get total bandwidth from maximum and minimum.
    Vector<double> start_freqs = chan_freqs - chan_widths / 2.0;
    Vector<double> end_freqs = chan_freqs + chan_widths / 2.0;
    double total_bandwidth = max(end_freqs) - min(start_freqs);

    // Add a row to the SPECTRAL_WINDOW sub-table.
    {
        Table spw(p->ms->tableName() + "/SPECTRAL_WINDOW", Table::Update);
        spw.addRow();
        ScalarColumn<int> measFreqRef(spw, "MEAS_FREQ_REF");
        ArrayColumn<double> chanFreq(spw, "CHAN_FREQ");
        ScalarColumn<double> refFrequency(spw, "REF_FREQUENCY");
        ArrayColumn<double> chanWidth(spw, "CHAN_WIDTH");
        ArrayColumn<double> effectiveBW(spw, "EFFECTIVE_BW");
        ArrayColumn<double> resolution(spw, "RESOLUTION");
        ScalarColumn<bool> flagRow(spw, "FLAG_ROW");
        ScalarColumn<int> freqGroup(spw, "FREQ_GROUP");
        ScalarColumn<std::string> freqGroupName(spw, "FREQ_GROUP_NAME");
        ScalarColumn<int> ifConvChain(spw, "IF_CONV_CHAIN");
        ScalarColumn<std::string> name(spw, "NAME");
        ScalarColumn<int> netSideband(spw, "NET_SIDEBAND");
        ScalarColumn<int> numChan(spw, "NUM_CHAN");
        ScalarColumn<double> totalBandwidth(spw, "TOTAL_BANDWIDTH");
        measFreqRef.put(row, 5); // MFrequency::TOPO
        chanFreq.put(row, chan_freqs);
        refFrequency.put(row, ref_freq);
        chanWidth.put(row, chan_widths);
        effectiveBW.put(row, chan_widths);
        resolution.put(row, chan_widths);
        flagRow.put(row, false);
        freqGroup.put(row, 0);
        freqGroupName.put(row, "");
        ifConvChain.put(row, 0);
        name.put(row, "");
        netSideband.put(row, 0);
        numChan.put(row, num_channels);
        totalBandwidth.put(row, total_bandwidth);
    }
}

static int receptor1(int stokes_type)
{
    const int rec1 = (stokes_type - 1) % 4;
    return (rec1 < 2) ? 0 : 1;
}

static int receptor2(int stokes_type)
{
    const int rec2 = (stokes_type - 1) % 4;
    return (rec2 == 0 || rec2 == 2) ? 0 : 1;
}

void oskar_ms_add_pol(oskar_MeasurementSet* p, unsigned int num_pols)
{
    if (!p->ms) return;

    // Set up the correlation type, based on number of polarisations.
    Vector<int> corr_type(num_pols);
    // Note that Stokes::XX, Stokes::XY, Stokes::YX and Stokes::YY
    // are mapped to the integers 9, 10, 11, 12.
    corr_type(0) = 9; // Stokes::XX; Can't be Stokes I if num_pols = 1! (Throws exception.)
    if (num_pols == 2)
    {
        corr_type(1) = 12; // Stokes::YY;
    }
    else if (num_pols == 4)
    {
        corr_type(1) = 10; // Stokes::XY;
        corr_type(2) = 11; // Stokes::YX;
        corr_type(3) = 12; // Stokes::YY;
    }

    // Set up the correlation product, based on number of polarisations.
    Matrix<int> corr_product(2, num_pols);
    for (unsigned int i = 0; i < num_pols; ++i)
    {
        corr_product(0, i) = receptor1(corr_type(i));
        corr_product(1, i) = receptor2(corr_type(i));
    }

    // Create a new row, and fill the columns.
    Table pol(p->ms->tableName() + "/POLARIZATION", Table::Update);
    unsigned int row = pol.nrow();
    pol.addRow();
    ArrayColumn<int> corrType(pol, "CORR_TYPE");
    ArrayColumn<int> corrProduct(pol, "CORR_PRODUCT");
    ScalarColumn<int> numCorr(pol, "NUM_CORR");
    corrType.put(row, corr_type);
    corrProduct.put(row, corr_product);
    numCorr.put(row, num_pols);
}
