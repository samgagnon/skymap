import healpy as hp
import numpy as np

from astropy.cosmology import Planck18, z_at_value
from astropy import units as u
from astropy.constants import c, k_B, m_p

import matplotlib.pyplot as plt
rc = {"font.family" : "serif", 
      "mathtext.fontset" : "stix"}
plt.rcParams.update(rc)
plt.rcParams["font.serif"] = ["Times New Roman"] + plt.rcParams["font.serif"]
plt.rcParams.update({'font.size': 14})
# plt.style.use('dark_background')
import matplotlib as mpl
label_size = 20
font_size = 30
mpl.rcParams['xtick.labelsize'] = label_size 
mpl.rcParams['ytick.labelsize'] = label_size

from astropy.io import fits

gsm_150MHz = np.load('./gsm_150MHz.npy')
DEC = np.linspace(-90, 90, 512)
RA = np.linspace(0, 24, 512)
# southern_sky = (DEC<10)#*(DEC>-50)
southern_sky = ~np.isnan(DEC)

# from the HERA CC utils package
# _stripes = {
#     "hera": (-35, -25, 0, 24),
#     # From Aihara et al. 2018, Table 5.
#     "hsc_north": (42, 44.5, "13h20m00s", "16h40m00s"),
#     "hsc_spring": (-2, 5, "09h00m00s", "15h30m00s"),
#     "hsc_fall": (-1, 7, "22h00m00s", "02h40m00s"),
# }

nside = 512

# I don't know how La Plante et al came up with these coordinates. I need to find a source.
roman_x = [0.8888888888888893, 1.5555555555555536, 1.654321741174769, 1.9506180374710596, 2.518518518518519, 2.962962962962962, 3.160493073640044, 3.5802476671006964, 4.839506926359954, 5.308641221788195, 5.13580322265625, 4.543210630063655, 4.49382640697338, 3.703703703703699, 3.679011592158563, 3.679011592158563, 3.432099518952544, 2.6913587782118036, 2.4197523328993036, 1.8518518518518547, 1.6049375180844905, 1.1358032226562464]
roman_y = [-20.47244094488189, -24.93438720703125, -36.22047244094489, -38.3202139786848, -38.84514635942115, -36.4829416350117, -30.446198230653295, -29.92125984251968, -37.92651319128322, -36.22047244094489, -13.91076515978716, -9.055118110236222, -3.280843899944635, 3.149606299212607, 9.317584300604402, 9.317584300604402, 13.64829296202172, 11.286088237612269, 7.874015748031503, -1.8372723436730993, -14.304465947188731, -16.92913385826772]

# From Aihara et al. 2018, Table 5

ska_contour = np.zeros((nside, nside))
ska_contour[(DEC[:,np.newaxis] + 38)**2 + (RA[np.newaxis,:]*180/24 - 12*180/24)**2 < 9] = 1

from matplotlib.patches import Ellipse
# SKA FWHM from 21cmSense
ska = Ellipse((22, -40), width=2.356*24/180, height=2.356,
                  edgecolor='orange', facecolor='orange', linewidth=0, alpha=0.3)

# https://arxiv.org/abs/2111.05927 COMAP source
comap = Ellipse((1.6957, 0), width=2*1.16*24/180, height=1.16*2,
                  edgecolor='yellow', facecolor='yellow', linewidth=0, alpha=0.3)
# CCAT covers a FoV NOT a beam! same for COMAP!!!

ccat_cosmos = Ellipse((10.008, 2.12), width=4.9*24/180, height=4.9,
                      edgecolor='yellow', facecolor='yellow', linewidth=0, alpha=0.3)

# MWA Southern Sky Surveys
# locations from https://arxiv.org/pdf/1608.06281
# FWHM from https://arxiv.org/html/2506.14310v1
# fwhm_mwa = 18.5  # in degrees
# mwa1 = Ellipse((0, -27), width=14*24/180, height=2*fwhm_mwa,
#                   edgecolor='white', facecolor='white', linewidth=0, alpha=0.5)
# mwa2 = Ellipse((4, -30), width=14*24/180, height=2*fwhm_mwa,
#                   edgecolor='white', facecolor='white', linewidth=0, alpha=0.5)
# mwa3 = Ellipse((11.33, -10), width=14*24/180, height=2*fwhm_mwa,
#                   edgecolor='white', facecolor='white', linewidth=0, alpha=0.5)
# mwa4 = Ellipse((24, -27), width=14*24/180, height=2*fwhm_mwa,
#                   edgecolor='white', facecolor='white', linewidth=0, alpha=0.5)

# plt.hist(np.log10(gsm_150MHz[::-1]).flatten())
# plt.show()
# quit()

fig, axs = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True, sharey=True, width_ratios=[3, 1])

pcm = axs[0].pcolormesh(RA, DEC[southern_sky], \
                  np.log10(gsm_150MHz[::-1]), \
                  cmap='hot', norm=mpl.colors.Normalize(vmin=2.5, vmax=5))

# euclid south
x = np.array([3.754368953936756, 3.754368953936756, 3.751820410436211, 3.754368953936756, 3.751820410436211, 3.7603155424754657, 3.7713592180152657, 3.819781544525625, 3.9115291105452523, 3.959951437055611, 4.004975757415494, 4.0533980839258525, 4.0533980839258525, 4.078883518931304, 4.094174779934575, 4.145995112595411, 4.191868895605225, 4.239441759465652, 4.286165005125397, 4.332038788135211, 4.381310655070877, 4.43907761515811, 4.457766960087233, 4.445873783009814, 4.446723245659745, 4.367718397142844, 4.337985415561608, 4.289563089051249, 4.274271828047978, 4.241140762540891, 4.19441743910577, 4.147694193446025, 4.127305845441663, 4.103519413511449, 4.0533980839258525, 4.010922307066515, 3.9633495209814633, 3.862257282497274, 3.821480586488551])
y = np.array([-50.46006385290724, -49.76996807354638, -49.43769954033512, -48.990415043897045, -48.30031926453619, -47.993610029264694, -47.865814709568724, -47.80191675722001, -47.175718930207864, -47.15015963226809, -46.830671040527434, -46.76677308817873, -46.76677308817873, -46.549521103195715, -46.434505139968905, -46.06389795234871, -46.08945695778776, -45.70607041369839, -45.74440906810733, -46.06389795234871, -46.10223660675764, -46.57507981613405, -47.2651755954949, -47.6869007939932, -48.338657918945124, -48.96485633095872, -49.143769661532794, -49.30990422063915, -49.412140242395346, -49.527156205622155, -49.89776339324236, -49.948881404120456, -50.102236021756205, -50.20447262851385, -50.58785917260321, -50.58785917260321, -50.92012770581448, -50.93290706228364, -50.869009109934936])
order = np.argsort(np.arctan2(y - y.mean(), x - x.mean()))
axs[0].fill(x[order], y[order], color='white', alpha=0.5, edgecolor='none', linewidth=2)
# euclid fornax
x = np.array([3.421902386684589, 3.421902386684589, 3.491051310664999, 3.586170215203918, 3.656257812490153, 3.6559449404855684, 3.6596996337088674, 3.6790988724805667, 3.6862953582765443, 3.6803504464370116, 3.656257812490153, 3.656570713140773, 3.6331038804951548, 3.621214028170053, 3.601501888747734, 3.586170215203918, 3.586170215203918, 3.5389236492620606, 3.493241557927269, 3.4672715916917785])
y = np.array([-29.011764705882353, -26.878431611902574, -26.352941176470587, -26.360784373563877, -26.8862746294807, -27.239215805951286, -27.592156982421876, -27.85098051183364, -27.945098158892463, -28.29803933536305, -28.627451100068935, -29.003921688304228, -29.270588235294117, -29.341176470588234, -29.694117647058825, -29.81960808249081, -29.81960808249081, -29.88235294117647, -29.67843161190257, -29.341176470588234])
order = np.argsort(np.arctan2(y - y.mean(), x - x.mean()))
axs[0].fill(x[order], y[order], color='white', alpha=0.5, edgecolor='none', linewidth=2)
# roman
x = np.array([1.700415847485595, 1.700415847485595, 1.582524247188309, 0.9237169570513569, 1.117891600297286, 1.6380025352868477, 1.818307765233403, 2.6712900160668056, 3.6976418378455116, 3.6976418378455116, 4.453536608330689, 4.522884944629647, 4.529819333828811, 5.133148018416701, 5.306518541713571, 5.306518541713571, 4.8141470682238, 4.8141470682238, 3.579750237548226, 3.1914009510563677, 2.976421552960334, 2.553397780868476, 1.977808557780376])
y = np.array([-36.525096627457174, -36.525096627457174, -25.231660666693, -20.598456169969232, -17.12355279742641, -14.131271947580231, -3.030887647035591, 10.579150562090476, 10.675676392200238, 3.4362943660693546, -2.6447887451646466, -4.864862954132697, -9.11196854898553, -14.034748326754531, -35.75289440514717, -35.75289440514717, -37.876444993289525, -37.876444993289525, -29.768337124022928, -29.961388784242473, -36.42856858806335, -38.64865163416766, -38.262548313728594])
order = np.argsort(np.arctan2(y - y.mean(), x - x.mean()))
axs[0].fill(x[order], y[order], color='white', alpha=0.5, edgecolor='none', linewidth=2)
xmm31_x = [2.4818126133920564, 2.4822199577477657, 2.402382888031579, 2.401568236612512]
xmm31_y = [-5.467889908256881, -3.993883885374857, -3.975535261521646, -5.461773793631737]
xmm32_x = [2.409714862680239, 2.409714862680239, 2.330692481675471, 2.3302851373197617]
xmm32_y = [-4.061162266162557, -5.541284403669724, -5.522935779816513, -4.061162266162557]
xmm33_x = [2.3384317633874883, 2.3388391077431976, 2.259002038027011, 2.258594730963653]
xmm33_y = [-4.165137614678899, -5.620795293685493, -5.626911408310637, -4.177370123906966]
axs[0].fill(xmm31_x, xmm31_y, color='white', alpha=0.5, edgecolor='none', linewidth=2)
axs[0].fill(xmm32_x, xmm32_y, color='white', alpha=0.5, edgecolor='none', linewidth=2)
axs[0].fill(xmm33_x, xmm33_y, color='white', alpha=0.5, edgecolor='none', linewidth=2)
hsc1_x = np.array([8 + 30/60, 8 + 30/60, 15, 15])
hsc1_y = np.array([-2, 5, 5, -2])
hsc2_x = np.array([22, 22, 24, 24])
hsc2_y = np.array([-1, 7, 7, -1])
hsc3_x = np.array([0, 0, 2 + 40/60, 2 + 40/60])
hsc3_y = np.array([-1, 7, 7, -1])
axs[0].fill(hsc1_x, hsc1_y, color='white', alpha=0.5, edgecolor='none', linewidth=2)
axs[0].fill(hsc2_x, hsc2_y, color='white', alpha=0.5, edgecolor='none', linewidth=2)
axs[0].fill(hsc3_x, hsc3_y, color='white', alpha=0.5, edgecolor='none', linewidth=2)
cosmos_center_x, cosmos_center_y = np.array([10.008, 2.12])
x_width = 0.983*24/2/180
cosmos_x = np.array([cosmos_center_x-x_width, cosmos_center_x-x_width, \
                     cosmos_center_x+x_width, cosmos_center_x+x_width])
cosmos_y = np.array([cosmos_center_y-0.983/2, cosmos_center_y+0.983/2, \
                     cosmos_center_y+0.983/2, cosmos_center_y-0.983/2])
axs[0].fill(cosmos_x, cosmos_y, color='white', alpha=0.5, edgecolor='none', linewidth=2)
# https://www.mpe.mpg.de/XraySurveys/CDFS/ goods-s, e-cdf-s
ecdfs_x = np.array([7.124350452771102, 7.123262839578326, 7.077945617680795, 7.076314197891632, 7.02864049180686, 7.029546830602286])
ecdfs_y = np.array([-28.09574466461831, -27.535106374862348, -27.535106374862348, -27.52234041741554, -27.532978723404256, -28.098936153980013])
axs[0].fill(ecdfs_x, ecdfs_y, color='white', alpha=0.5, edgecolor='none', linewidth=2)
candels_x = np.array([7.086465265421309, 7.089909362801325, 7.092447137981575, 7.092084589186876, 7.095528703162552, 7.096253784156289, 7.095166170963513, 7.096072509758939, 7.10078549472908, 7.098247736144491, 7.09353475117435, 7.092265863584226, 7.08392749024106, 7.080483392861044, 7.077401811084407, 7.074682778102469, 7.069244712138591, 7.071782487318841, 7.071782487318841, 7.065800614758576, 7.067250760150389, 7.063444113975676, 7.062900307379287, 7.061631419789163, 7.063081581776637, 7.0583685802108365])
candels_y = np.array([-27.64574466461831, -27.696808494405545, -27.707446824743393, -27.73404255319149, -27.75, -27.812765973679564, -27.829787234042556, -27.849999983767248, -27.864893617021277, -27.904255302916184, -27.89574469708382, -27.918085122615732, -27.921276611977436, -27.939361685894905, -27.931914893617023, -27.959574484317862, -27.930851080062542, -27.91276595744681, -27.890425531914893, -27.875531898660864, -27.861702127659576, -27.844680867296585, -27.81914895240297, -27.79468085106383, -27.780851080062543, -27.695744680851064])
candels_center_x, candels_center_y = np.mean(candels_x), np.mean(candels_y)
ccat_candels = Ellipse((candels_center_x, candels_center_y), width=4.9*24/180, height=4.9,
                      edgecolor='yellow', facecolor='yellow', linewidth=0, alpha=0.3)
axs[0].fill(candels_x, candels_y, color='white', alpha=0.5, edgecolor='none', linewidth=2)
for idx in [0, 1]:
    fresco_x = np.array([3.547, 3.547, 3.537, 3.537])
    fresco_y = np.array([-27.875, -27.727, -27.727, -27.875])
    axs[idx].fill(fresco_x, fresco_y, color='white', alpha=0.5, edgecolor='none', linewidth=2)
    muse_wide_x = np.array([3.549015810215892, 3.5485810279218644, 3.547494070829789, 3.5470790510794585, 3.548225296707295, 3.546150197955642, 3.5352411073755223, 3.538007905107946, 3.538007905107946])
    muse_wide_y = np.array([-27.829567781172784, -27.812514732300443, -27.819115910884477, -27.80398821415965, -27.79903733022162, -27.72147347556383, -27.778958736968015, -27.884852651814082, -27.884852651814082])
    axs[idx].fill(muse_wide_x, muse_wide_y, color='white', alpha=0.5, edgecolor='none', linewidth=2)
    udf_x = np.array([3.5470592885357615, 3.544292489898667, 3.541822134845051, 3.544509880593345])
    udf_y = np.array([-27.7852848706413, -27.75062868307511, -27.78831041502256, -27.82296660258875])
    axs[idx].fill(udf_x, udf_y, color='white', alpha=0.5, edgecolor='none', linewidth=2)
    udf_10_x = np.array([3.5450632408635667, 3.5450632408635667, 3.5437193679894197, 3.5437193679894197])
    udf_10_y = np.array([-27.786660120376553, -27.767956776858203, -27.76768173194745, -27.786385062875052])
    axs[idx].fill(udf_10_x, udf_10_y, color='white', alpha=0.5, edgecolor='none', linewidth=2)
axs[0].add_patch(ska)
axs[0].add_patch(comap)
axs[0].add_patch(ccat_cosmos)
axs[0].add_patch(ccat_candels)

axs[0].set_xlabel(r'Right ascension [h]', fontsize=font_size)
axs[0].set_ylabel(r'Declination [deg]', fontsize=font_size)
axs[0].set_ylim(-60, 0)
axs[0].set_xlim(0, 24)
axs[1].yaxis.tick_right()

SCALE = 7

black_square = np.zeros((20, 20))
side = np.linspace(-60, 10, 20)
axs[1].pcolormesh(side, side, black_square, cmap='grey')

bbox = axs[1].get_window_extent().transformed(fig.dpi_scale_trans.inverted())
aspect_ratio = bbox.width / bbox.height
ska = Ellipse((-25, -30), width=SCALE*2.356/aspect_ratio, height=SCALE*2.356,
                  edgecolor='orange', facecolor='orange', linewidth=0, alpha=0.5)
ccat_cosmos = Ellipse((-25, -25), width=SCALE*4.9/aspect_ratio, height=SCALE*4.9,
                      edgecolor='yellow', facecolor='yellow', linewidth=0, alpha=0.5)
axs[1].add_patch(ccat_cosmos)
axs[1].add_patch(ska)

x = np.array([-40, -40, -40+SCALE/aspect_ratio, -40+SCALE/aspect_ratio])
y = np.array([-20, -20+SCALE, -20+SCALE, -20])
axs[1].fill(x, y, color='white', alpha=0.7, edgecolor='none', linewidth=2)
x = np.array([-25, -25, -25+SCALE*np.sqrt(1.4)/aspect_ratio, -25+SCALE*np.sqrt(1.4)/aspect_ratio])
y = np.array([-20, -20+SCALE*np.sqrt(1.4), -20+SCALE*np.sqrt(1.4), -20])
axs[1].fill(x, y, color='white', alpha=0.7, edgecolor='none', linewidth=2)

# axs[1].set_yticks([])
axs[1].set_xticks([])

# plt.show()
plt.savefig('/mnt/c/Users/sgagn/Documents/phd/cross_correlation/figures/skymap.pdf', dpi=3000)