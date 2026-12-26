//cache for predictions
const predictionCache = new Map();

//normalization mode: true = zoom-based, false = consistent
let useZoomNormalization = localStorage.getItem('useZoomNormalization') !== 'false';

console.log('App.js loaded');
console.log('Normalization mode:', useZoomNormalization ? 'zoom-aware' : 'consistent');

try {
    var map = L.map('map').setView({ lat: 51.505, lng: -0.09 }, 13);
    console.log('Map created');
} catch (error) {
    console.error('Error creating map:', error);
}

L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
    maxZoom: 19,
    attribution: '&copy; <a href="http://www.openstreetmap.org/copyright">OpenStreetMap</a>'
}).addTo(map);

//checks if heatLayer is possible
if (typeof L.heatLayer === 'function') {
    console.log('HeatLayer available');
    var heat = L.heatLayer([], {
        radius: 40,
        blur: 20,
        maxZoom: 17,
        minOpacity: 0.3,
        gradient: { 0.2: 'blue', 0.5: 'lime', 0.8: 'yellow', 1: 'red' }
    }).addTo(map);
} else {
    console.log('Using SVG heatmap layer');
    //creates an SVG-based heatmap layer
    var SVGHeatLayer = L.Layer.extend({
        initialize: function (data, options) {
            this._data = data || [];
            L.setOptions(this, options);
        },

        onAdd: function (map) {
            this._map = map;
            //create SVG element with correct namespace
            this._svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');

            //get map size and set dimensions
            const size = this._map.getSize();
            this._svg.setAttribute('width', size.x);
            this._svg.setAttribute('height', size.y);
            this._svg.setAttribute('viewBox', `0 0 ${size.x} ${size.y}`);

            //styling to make it visible
            this._svg.setAttribute('style', `
                position: absolute;
                top: 0;
                left: 0;
                width: ${size.x}px !important;
                height: ${size.y}px !important;
                pointer-events: none;
                z-index: 500;
                display: block;
            `);

            map.getPanes().overlayPane.appendChild(this._svg);
            console.log(`[SVG] layer added to map - size: ${size.x}x${size.y}`);
            console.log('[SVG] element:', this._svg);

            map.on('move', this._redraw, this);
            map.on('moveend', this._redraw, this);
            map.on('zoom', this._redraw, this);
            this._redraw();
        },

        onRemove: function (map) {
            map.getPanes().overlayPane.removeChild(this._svg);
            map.off('move', this._redraw, this);
            map.off('moveend', this._redraw, this);
            map.off('zoom', this._redraw, this);
        },

        setLatLngs: function (data) {
            this._data = data;
            this._redraw();
        },

        _redraw: function () {
            if (!this._svg || !this._map) {
                console.warn('[SVG] Cannot redraw - svg/map missing');
                return;
            }

            //current map size
            const size = this._map.getSize();

            //update SVG dimensions to match map size
            this._svg.setAttribute('width', size.x);
            this._svg.setAttribute('height', size.y);
            this._svg.setAttribute('viewBox', `0 0 ${size.x} ${size.y}`);

            //clear existing circles
            while (this._svg.firstChild) {
                this._svg.removeChild(this._svg.firstChild);
            }

            //render from highest to lowest intensity
            const sortedData = [...this._data].sort((a, b) => (a[2] || 0) - (b[2] || 0));

            console.log(`[SVG] Rendering ${sortedData.length} circles at size ${size.x}x${size.y}`);

            sortedData.forEach((point) => {
                const latlng = L.latLng(point[0], point[1]);
                const pixel = this._map.latLngToContainerPoint(latlng);
                const intensity = point[2] || 0.5;

                //calculate radius based on zoom level
                const zoom = this._map.getZoom();
                let baseRadius;
                if (zoom <= 3) {
                    baseRadius = 60;
                } else if (zoom <= 6) {
                    baseRadius = 50;
                } else if (zoom === 8 || zoom === 9) {
                    baseRadius = 25;
                } else if (zoom <= 10) {
                    baseRadius = 20;
                } else if (zoom >= 14) {
                    baseRadius = 12;
                } else {
                    baseRadius = 15;
                }
                baseRadius = Math.max(8, Math.min(60, baseRadius));
                const radius = baseRadius;

                //create SVG circle
                const circle = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
                circle.setAttribute('cx', pixel.x);
                circle.setAttribute('cy', pixel.y);
                circle.setAttribute('r', radius);
                circle.setAttribute('fill', this._getColor(intensity));
                circle.setAttribute('fill-opacity', '0.5');
                circle.setAttribute('stroke', 'black');
                circle.setAttribute('stroke-width', '1.5');
                circle.setAttribute('stroke-opacity', '0.3');

                this._svg.appendChild(circle);
            });

            console.log(`[SVG] Redraw complete - ${sortedData.length} circles rendered`);
        },

        _getColor: function (intensity) {
            if (intensity < 0.25) return 'rgb(0, 0, 255)';
            if (intensity < 0.4) return 'rgb(0, 200, 100)';
            if (intensity < 0.6) return 'rgb(0, 255, 0)';
            if (intensity < 0.75) return 'rgb(255, 140, 0)';
            if (intensity < 0.9) return 'rgb(255, 69, 0)';
            return 'rgb(255, 0, 0)';
        }
    });

    var heat = new SVGHeatLayer([], {
        minOpacity: 0.3
    }).addTo(map);
}

//updates heatmap with ML predictions using batch requests
async function updateHeatmap() {
    console.log(`[updateHeatmap] called - zoom: ${map.getZoom()}, normalization mode: ${useZoomNormalization ? 'ZOOM-BASED' : 'CONSISTENT'}`);

    const bounds = map.getBounds();
    const heatData = [];
    const zoomLevel = map.getZoom();

    console.log(`[updateHeatmap] Map bounds - N:${bounds.getNorth().toFixed(3)}, S:${bounds.getSouth().toFixed(3)}, E:${bounds.getEast().toFixed(3)}, W:${bounds.getWest().toFixed(3)}`);

    //keep only cached values for current zoom level,current viewport, current normalization mode
    const keysToDelete = [];
    for (let [key, value] of predictionCache.entries()) {
        const parts = key.split(',');
        if (parts.length >= 3) {
            const lat = parseFloat(parts[0]);
            const lng = parseFloat(parts[1]);
            const zoom = parseInt(parts[2]);
            const normMode = parts.length > 3 ? parts[3] === 'true' : true;

            //delete if wrong zoom, outside viewport, or different normalization mode
            if (zoom !== zoomLevel || lat < bounds.getSouth() || lat > bounds.getNorth() ||
                lng < bounds.getWest() || lng > bounds.getEast() || normMode !== useZoomNormalization) {
                keysToDelete.push(key);
            }
        }
    }
    keysToDelete.forEach(key => predictionCache.delete(key));

    console.log(`[Cache cleanup] Deleted ${keysToDelete.length} expired entries. Remaining: ${predictionCache.size}`);

    //adjust grid size based on zoom level
    let gridSize = 1.0;
    if (zoomLevel <= 2) gridSize = 0.5;       //world view 
    else if (zoomLevel <= 4) gridSize = 0.3;  //country view 
    else if (zoomLevel <= 6) gridSize = 0.15; //regional view 
    else if (zoomLevel <= 9) gridSize = 0.2;  //city view (slightly larger grid for better caching at mid zooms)
    else if (zoomLevel <= 10) gridSize = 0.08; //city
    else if (zoomLevel <= 12) gridSize = 0.04; //town 
    else if (zoomLevel <= 15) gridSize = 0.02; //neighborhood 
    else gridSize = 0.01;

    console.log(`[Zoom ${zoomLevel}] Updating heatmap with ${useZoomNormalization ? 'ZOOM-BASED' : 'CONSISTENT'} normalization, cache size: ${predictionCache.size}, clearing ${keysToDelete.length} old entries`);

    //generates grid across visible map with proper bounds
    const locationsToPredict = [];
    const cachedLocations = [];

    //check it covers the entire visible area
    const south = bounds.getSouth();
    const north = bounds.getNorth();
    const west = bounds.getWest();
    const east = bounds.getEast();

    for (let lat = south; lat <= north; lat += gridSize) {
        for (let lng = west; lng <= east; lng += gridSize) {
            const key = `${lat.toFixed(3)},${lng.toFixed(3)},${zoomLevel},${useZoomNormalization}`;
            if (predictionCache.has(key)) {
                //cached prediction
                cachedLocations.push({ key, lat, lng, density: predictionCache.get(key) });
            } else {
                //adds to batch prediction queue
                locationsToPredict.push([lat, lng]);
            }
        }
    }

    console.log(`Using ${cachedLocations.length} cached predictions, requesting ${locationsToPredict.length} new predictions`);
    console.log(`Grid coverage: lat ${south.toFixed(3)}-${north.toFixed(3)}, lng ${west.toFixed(3)}-${east.toFixed(3)}, gridSize: ${gridSize}`);
    if (locationsToPredict.length > 0) {
        console.log(`Sample locations to request: ${locationsToPredict.slice(0, 3).map(l => `[${l[0].toFixed(3)},${l[1].toFixed(3)}]`).join(', ')}`);
    }

    //adds cached data to results - only if within current bounds
    cachedLocations.forEach(item => {
        if (item.lat >= south && item.lat <= north && item.lng >= west && item.lng <= east) {
            heatData.push([item.lat, item.lng, item.density]);
        }
    });

    //fetches batch predictions with zoom level and normalization mode
    if (locationsToPredict.length > 0) {
        console.log(`[DEBUG] fetching ${locationsToPredict.length} predictions from backend`);
        console.log(`[DEBUG] sample locations to predict:`, locationsToPredict.slice(0, 3));
        try {
            const response = await fetch('http://localhost:5000/predict_batch', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    locations: locationsToPredict,
                    zoom: zoomLevel,
                    use_zoom_normalization: useZoomNormalization
                })
            });

            console.log(`[DEBUG] fetching response status:`, response.status, response.statusText);

            const data = await response.json();
            console.log(`[DEBUG] received ${data.predictions?.length || 0} predictions from backend`);

            if (data.predictions) {
                data.predictions.forEach(pred => {
                    //only add if within bounds
                    if (pred.lat >= south && pred.lat <= north && pred.lng >= west && pred.lng <= east) {
                        //use rounded values for bigger coverage and better cache hits
                        const latRounded = parseFloat(pred.lat.toFixed(3));
                        const lngRounded = parseFloat(pred.lng.toFixed(3));
                        const key = `${latRounded},${lngRounded},${zoomLevel},${useZoomNormalization}`;
                        predictionCache.set(key, pred.density);
                        heatData.push([latRounded, lngRounded, pred.density]);
                    }
                });
                console.log(`[DEBUG] added ${data.predictions.length} predictions to heatmap, heatData now has ${heatData.length} points`);
            } else {
                console.warn('[DEBUG] no predictions in response data');
            }
        } catch (error) {
            console.error('Batch prediction error:', error);
            console.error('Error details:', error.message, error.stack);
        }
    } else {
        console.log('[DEBUG] no new predictions needed (all cached)');
    }

    console.log('Total heatmap data points:', heatData.length, 'Sample:', heatData.slice(0, 5));

    //update heatmap
    if (heat && typeof heat.setLatLngs === 'function') {
        heat.setLatLngs(heatData);
        console.log('Heatmap updated:', heatData.length, 'points');
    } else {
        console.warn('Heat layer not available');
    }
}

//prevents excessive API calls
let updateTimeout;
function debouncedUpdateHeatmap() {
    console.log('[debouncedUpdateHeatmap] Called - scheduling updateHeatmap in 100ms');
    clearTimeout(updateTimeout);
    updateTimeout = setTimeout(() => {
        console.log('[debouncedUpdateHeatmap] Timeout sent - executing updateHeatmap');
        updateHeatmap();
    }, 100);
}

//clear cache when zoom changes
let previousZoom = map.getZoom();
let previousBounds = null;

map.on('move', function () {
    //update heatmap during panning (with debounce to prevent excessive API calls)
    console.log('[EVENT] move - trigger debouncedUpdateHeatmap');
    debouncedUpdateHeatmap();
});

map.on('zoomstart', function () {
    //clear entire cache only when zoom changes (not when panning)
    predictionCache.clear();
    console.log('[EVENT] zoomstart - cache cleared for zoom end');
});

map.on('zoomend', function () {
    const currentZoom = map.getZoom();
    previousZoom = currentZoom;
    console.log(`[EVENT] zoomend at level ${currentZoom} - trigger updateHeatmap`);
    debouncedUpdateHeatmap();
});

map.on('moveend', function () {
    //final update after pan completes
    console.log('[EVENT] moveend - trigger final updateHeatmap');
    debouncedUpdateHeatmap();
});

//update heatmap on map changes
map.on('moveend', debouncedUpdateHeatmap);
map.on('move', debouncedUpdateHeatmap);  //update during panning too
map.on('resize', debouncedUpdateHeatmap);

//starting load
updateHeatmap();

//toggle heatmap
document.getElementById('toggleHeatmap').addEventListener('click', function () {
    if (heat && map.hasLayer(heat)) {
        map.removeLayer(heat);
        this.textContent = 'Show Population Density Heatmap';
    } else if (heat) {
        map.addLayer(heat);
        this.textContent = 'Hide Population Density Heatmap';
    } else {
        alert('Heatmap not available');
    }
});

//toggle normalization mode
const normalizationButton = document.getElementById('toggleNormalization');
normalizationButton.textContent = useZoomNormalization ? 'Switch to Consistent Normalization' : 'Switch to Zoom-Based Normalization';
normalizationButton.addEventListener('click', function () {
    useZoomNormalization = !useZoomNormalization;
    localStorage.setItem('useZoomNormalization', useZoomNormalization);
    this.textContent = useZoomNormalization ? 'Switch to Consistent Normalization' : 'Switch to Zoom-Based Normalization';

    // Clear cache and update heatmap
    predictionCache.clear();
    updateHeatmap();
    console.log('Normalization mode changed to:', useZoomNormalization ? 'zoom-aware' : 'consistent');
});