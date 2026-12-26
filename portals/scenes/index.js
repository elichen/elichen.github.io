// The first entry opens by default. Keep IDs stable for shared links.
// Preview and audio paths are relative to the app, imports to this file.
export const scenes = [
    {
        id: 'neon-district',
        name: 'Neon District',
        preview: 'assets/city-preview.webp',
        audio: 'assets/city.mp3',
        weather: 'Rain',
        accent: '#82fbff',
        load: () => import('./city.js'),
    },
    {
        id: 'north-pole',
        name: 'North Pole',
        preview: 'assets/pole-preview.webp',
        audio: 'assets/pole.mp3',
        weather: 'Snow',
        accent: '#ffcf85',
        load: () => import('./pole.js'),
    },
    {
        id: 'santa-cruz-redwoods',
        name: 'Santa Cruz Redwoods',
        preview: 'assets/redwoods-preview.webp',
        audio: 'assets/redwoods.mp3',
        weather: 'Drifting pollen',
        accent: '#e0ee9f',
        load: () => import('./redwoods.js'),
    },
];
