/* Edit this file to add approved demo videos and update result snapshots. */
window.CIVI_CONTENT = {
  videos: {
    overview: '',
    wipe: '',
    peel: '',
    k4: '',
    weight: ''
  },
  /* Paths are relative to index.html, e.g. static/videos/wipe-board.mp4. */
  k4: [
    { name: 'DP-T (LIBERO-FT base)', score: 48, count: null, family: 'baseline' },
    { name: 'ResNet18 DP-Force', score: null, count: null, family: 'baseline' },
    { name: 'ImageNet ViT-B/16 DP-T', score: 43.33, count: '65 / 150', family: 'baseline' },
    { name: 'DP DINO', score: 69.33, count: null, family: 'baseline' },
    { name: 'ImageNet ViT-B/16 DP-Force', score: 72, count: '108 / 150', family: 'baseline' },
    { name: 'Contact-aware DP teacher', score: 82.67, count: '124 / 150', family: 'teacher' },
    { name: 'CIVI-DP DINO', score: 87.33, count: '131 / 150', family: 'civi' },
    { name: 'CIVI-DP ImageNet ViT-B/16', score: 77.33, count: '116 / 150', family: 'civi' },
    { name: 'π₀', score: 68, count: '102 / 150', family: 'baseline' },
    { name: 'CIVI-π₀', score: 79.33, count: '119 / 150', family: 'civi' }
  ],
  comparisons: {
    dino: { label: 'DINO · Diffusion Policy', baseline: 69.33, civi: 87.33 },
    imagenet: { label: 'ImageNet ViT-B/16 · Diffusion Policy', baseline: 43.33, civi: 77.33 },
    pi0: { label: 'π₀', baseline: 68, civi: 79.33 }
  }
};
