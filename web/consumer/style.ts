import type * as GeoJSON from "geojson";
import {
  language_script_pairs,
  layers as protomapsLayers,
  namedFlavor,
  type Flavor,
} from "@protomaps/basemaps";
import type {
  LayerSpecification,
  StyleSpecification,
} from "maplibre-gl";

export function resolveRuntimeOrigin(): string | null {
  if (typeof location === "undefined" || location.protocol === "file:") {
    return null;
  }
  if (location.origin && location.origin !== "null") {
    return location.origin;
  }
  return `${location.protocol}//${location.host || "app"}`;
}

function resolvePreferredBasemapLang(): string {
  if (typeof navigator === "undefined") return "en";
  const raw = (navigator.language || "en").toLowerCase();
  const base = raw.split("-")[0];
  const supported = new Set(language_script_pairs.map((p) => p.lang));
  if (supported.has(raw)) return raw;
  if (supported.has(base)) return base;
  return "en";
}

export function buildGoogleCalibratedFlavor(isDark: boolean): Flavor {
  const base = namedFlavor(isDark ? "dark" : "light");
  if (isDark) {
    return {
      ...base,
      background: "#0d1826",
      water: "#0d1826",
      earth: "#17202b",
      park_a: "#162b23",
      park_b: "#162b23",
      wood_a: "#152922",
      wood_b: "#152922",
      scrub_a: "#192924",
      scrub_b: "#192924",
      glacier: "#243447",
      sand: "#232520",
      beach: "#262822",
      buildings: "#212c3a",
      minor_a: "#293545",
      minor_b: "#253040",
      minor_service: "#212b38",
      minor_casing: "#131b24",
      major: "#38485e",
      major_casing_early: "#141c26",
      major_casing_late: "#141c26",
      highway: "#d99b26",
      highway_casing_early: "#784f08",
      highway_casing_late: "#784f08",
      link: "#b07d1e",
      link_casing: "#5e3e06",
      bridges_highway: "#e0a534",
      bridges_major: "#42546e",
    };
  }
  return {
    ...base,
    background: "#9cc8e4",
    water: "#9cc8e4",
    earth: "#f3f1ec",
    park_a: "#c8e6c9",
    park_b: "#cce8cc",
    wood_a: "#d2ead1",
    wood_b: "#d6ecd5",
    scrub_a: "#dcebd5",
    scrub_b: "#e0eed9",
    glacier: "#f8fbfd",
    sand: "#f5eedc",
    beach: "#f6ecc9",
    hospital: "#f9e8e8",
    school: "#f5efe0",
    industrial: "#ebe8e1",
    aerodrome: "#eae7e0",
    buildings: "#e4dfd6",
    minor_a: "#ffffff",
    minor_b: "#fcfbf9",
    minor_service: "#f7f5f0",
    minor_casing: "#dad4c9",
    major: "#ffffff",
    major_casing_early: "#c9c2b6",
    major_casing_late: "#c9c2b6",
    highway: "#fde293",
    highway_casing_early: "#e5a93c",
    highway_casing_late: "#e5a93c",
    link: "#fef0c2",
    link_casing: "#dfb15b",
    bridges_highway: "#fdd663",
    bridges_major: "#ffffff",
  };
}

export function landsToGeoJson(lands: number[][][]): GeoJSON.FeatureCollection {
  return {
    type: "FeatureCollection",
    features: lands.map((ring) => ({
      type: "Feature",
      properties: {},
      geometry: {
        type: "Polygon",
        coordinates: [ring],
      },
    })),
  };
}

export function buildSkySolveStyle(opts: {
  origin: string | null;
  isDark: boolean;
  offlineEarthGeoJson: GeoJSON.FeatureCollection;
  osmOverlayGeoJson: GeoJSON.FeatureCollection;
  fixGeoJson: GeoJSON.FeatureCollection;
}): StyleSpecification {
  const { origin, isDark, offlineEarthGeoJson, osmOverlayGeoJson, fixGeoJson } = opts;
  const flavor = buildGoogleCalibratedFlavor(isDark);
  const lang = resolvePreferredBasemapLang();

  const sources: StyleSpecification["sources"] = {
    "offline-earth": {
      type: "geojson",
      data: offlineEarthGeoJson,
    },
    "skysolve-osm": {
      type: "geojson",
      data: osmOverlayGeoJson,
    },
    "skysolve-fix": {
      type: "geojson",
      data: fixGeoJson,
    },
  };

  const layers: LayerSpecification[] = [];

  if (origin) {
    sources.protomaps = {
      type: "vector",
      tiles: [`${origin}/api/public/tiles/vector/{z}/{x}/{y}.mvt`],
      minzoom: 0,
      maxzoom: 15,
      attribution:
        '© <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap</a> · <a href="https://protomaps.com" target="_blank" rel="noopener">Protomaps</a> · <a href="https://mapterhorn.com/attribution" target="_blank" rel="noopener">Mapterhorn</a>',
    };

    sources["terrain-dem"] = {
      type: "raster-dem",
      tiles: [`${origin}/api/public/tiles/terrain/{z}/{x}/{y}.webp`],
      tileSize: 512,
      maxzoom: 14,
      encoding: "terrarium",
    };

    const baseLayers = protomapsLayers("protomaps", flavor, { lang });

    for (const lyr of baseLayers) {
      // Insert zero-blank offline continent underlay right before vector `earth`
      if (lyr.id === "earth") {
        layers.push({
          id: "offline-earth-fill",
          type: "fill",
          source: "offline-earth",
          maxzoom: 7,
          paint: {
            "fill-color": flavor.earth,
            "fill-opacity": 1,
          },
        });
      }

      // Insert Mapterhorn Swiss combined hillshade right before `water` so mountains/parks get crisp relief while water & roads stay clean
      if (lyr.id === "water") {
        layers.push({
          id: "terrain-hillshade",
          type: "hillshade",
          source: "terrain-dem",
          minzoom: 3,
          paint: {
            "hillshade-method": "combined",
            "hillshade-exaggeration": isDark ? 0.22 : 0.28,
            "hillshade-shadow-color": isDark ? "#05080f" : "#5c6670",
            "hillshade-highlight-color": isDark ? "#475569" : "#ffffff",
            "hillshade-accent-color": isDark ? "#1e293b" : "#8a9688",
          },
        } as LayerSpecification);
      }

      // Insert 3D multi-part extruded buildings right before symbol labels so street & POI labels float cleanly above skyscrapers
      if (lyr.id === "address_label") {
        layers.push({
          id: "buildings-3d",
          type: "fill-extrusion",
          source: "protomaps",
          "source-layer": "buildings",
          minzoom: 14.5,
          filter: [
            "in",
            ["get", "kind"],
            ["literal", ["building", "building_part"]],
          ],
          paint: {
            "fill-extrusion-color": isDark
              ? [
                  "interpolate",
                  ["linear"],
                  ["coalesce", ["get", "height"], 8],
                  0,
                  "#212c3a",
                  40,
                  "#2a384a",
                  160,
                  "#36485e",
                ]
              : [
                  "interpolate",
                  ["linear"],
                  ["coalesce", ["get", "height"], 8],
                  0,
                  "#e5e0d7",
                  40,
                  "#dcd6cb",
                  160,
                  "#d0c9bc",
                ],
            "fill-extrusion-height": [
              "interpolate",
              ["linear"],
              ["zoom"],
              14.5,
              0,
              15.1,
              ["coalesce", ["get", "height"], 8],
            ],
            "fill-extrusion-base": [
              "interpolate",
              ["linear"],
              ["zoom"],
              14.5,
              0,
              15.1,
              ["coalesce", ["get", "min_height"], 0],
            ],
            "fill-extrusion-opacity": isDark ? 0.88 : 0.86,
            "fill-extrusion-vertical-gradient": true,
          },
        });
      }

      layers.push(lyr);
    }
  } else {
    // Pure file:// offline fallback without HTTP server
    layers.push(
      {
        id: "background",
        type: "background",
        paint: { "background-color": flavor.water },
      },
      {
        id: "offline-earth-fill",
        type: "fill",
        source: "offline-earth",
        paint: { "fill-color": flavor.earth },
      },
      {
        id: "offline-earth-line",
        type: "line",
        source: "offline-earth",
        paint: {
          "line-color": isDark ? "#2d3f54" : "#8fb3c9",
          "line-width": 0.9,
        },
      },
    );
  }

  // Admin-published regional `.osm` & `.atlas` live overlays
  layers.push(
    {
      id: "skysolve-osm-polygons",
      type: "fill",
      source: "skysolve-osm",
      minzoom: 9,
      filter: ["==", ["geometry-type"], "Polygon"],
      paint: {
        "fill-color": [
          "match",
          ["get", "featureType"],
          "park",
          flavor.park_a,
          "water",
          flavor.water,
          "atlas",
          "rgba(56, 189, 248, 0.12)",
          flavor.buildings,
        ],
        "fill-opacity": 0.85,
      },
    },
    {
      id: "skysolve-osm-road-casing",
      type: "line",
      source: "skysolve-osm",
      minzoom: 10,
      filter: ["==", ["geometry-type"], "LineString"],
      layout: { "line-cap": "round", "line-join": "round" },
      paint: {
        "line-color": isDark ? "#111827" : "#cfc9be",
        "line-width": [
          "interpolate",
          ["exponential", 1.6],
          ["zoom"],
          10,
          2.2,
          15,
          8.5,
          18,
          18,
        ],
      },
    },
    {
      id: "skysolve-osm-roads",
      type: "line",
      source: "skysolve-osm",
      minzoom: 10,
      filter: ["==", ["geometry-type"], "LineString"],
      layout: { "line-cap": "round", "line-join": "round" },
      paint: {
        "line-color": [
          "match",
          ["get", "featureType"],
          ["primary", "secondary", "trunk", "motorway"],
          flavor.highway,
          flavor.minor_a,
        ],
        "line-width": [
          "interpolate",
          ["exponential", 1.6],
          ["zoom"],
          10,
          1.4,
          15,
          6.5,
          18,
          14.5,
        ],
      },
    },
  );

  if (origin) {
    layers.push({
      id: "skysolve-osm-labels",
      type: "symbol",
      source: "skysolve-osm",
      minzoom: 12.5,
      filter: ["all", ["==", ["geometry-type"], "LineString"], ["has", "name"]],
      layout: {
        "symbol-placement": "line",
        "text-field": ["get", "name"],
        "text-font": ["Noto Sans Medium"],
        "text-size": 12,
      },
      paint: {
        "text-color": isDark ? "#e2e8f0" : "#374151",
        "text-halo-color": isDark ? "#0f172a" : "#ffffff",
        "text-halo-width": 2,
      },
    });
  }

  // Live SkySolve PNT 1-Sigma True-Meter Geodesic Halo, Heading Frustum & Blue-Dot
  layers.push(
    {
      id: "skysolve-fix-halo-fill",
      type: "fill",
      source: "skysolve-fix",
      filter: ["==", ["get", "role"], "halo"],
      paint: {
        "fill-color": [
          "case",
          ["boolean", ["get", "coarse"], false],
          "#f59e0b",
          "#1a73e8",
        ],
        "fill-opacity": 0.16,
      },
    },
    {
      id: "skysolve-fix-halo-stroke",
      type: "line",
      source: "skysolve-fix",
      filter: ["==", ["get", "role"], "halo"],
      paint: {
        "line-color": [
          "case",
          ["boolean", ["get", "coarse"], false],
          "rgba(245, 158, 11, 0.55)",
          "rgba(26, 115, 232, 0.45)",
        ],
        "line-width": 1.5,
      },
    },
    {
      id: "skysolve-fix-heading-cone",
      type: "fill",
      source: "skysolve-fix",
      filter: ["==", ["get", "role"], "cone"],
      paint: {
        "fill-color": [
          "case",
          ["boolean", ["get", "coarse"], false],
          "#f59e0b",
          "#1a73e8",
        ],
        "fill-opacity": 0.28,
      },
    },
    {
      id: "skysolve-fix-dot-outer",
      type: "circle",
      source: "skysolve-fix",
      filter: ["==", ["get", "role"], "dot"],
      paint: {
        "circle-radius": [
          "case",
          ["boolean", ["get", "coarse"], false],
          11,
          9.5,
        ],
        "circle-color": "#ffffff",
        "circle-pitch-alignment": "map",
      },
    },
    {
      id: "skysolve-fix-dot-inner",
      type: "circle",
      source: "skysolve-fix",
      filter: ["==", ["get", "role"], "dot"],
      paint: {
        "circle-radius": [
          "case",
          ["boolean", ["get", "coarse"], false],
          8,
          6.8,
        ],
        "circle-color": [
          "case",
          ["boolean", ["get", "coarse"], false],
          "#f29900",
          "#1a73e8",
        ],
        "circle-pitch-alignment": "map",
      },
    },
  );

  const style: StyleSpecification = {
    version: 8,
    name: isDark ? "SkySolve Dark" : "SkySolve Light",
    projection: { type: "mercator" },
    sources,
    layers,
  };

  if (origin) {
    style.glyphs = `${origin}/api/public/tiles/fonts/{fontstack}/{range}.pbf`;
    style.sprite = `${origin}/api/public/tiles/sprites/${isDark ? "dark" : "light"}`;
  }

  return style;
}
