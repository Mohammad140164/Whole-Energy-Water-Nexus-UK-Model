# Example figure from the outputs: python scripts/07_example_figure.py MANN11 L0785_SMEA4Q-STHA4B
import xarray as xr, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as md, sys
O='/home/user/Whole-Energy-Water-Nexus-UK-Model/outputs/'; BUS, LINE = sys.argv[1], sys.argv[2]
sl=slice('2024-01-15','2024-01-21T23'); sl2=slice('2024-07-29','2024-08-04T23')
w=xr.open_dataset(O+'GB_ETYS2024_bus_weather_2024.nc').sel(bus=BUS, snapshot=sl)
d=xr.open_dataset(O+'GB_ETYS2024_bus_demand_2024.nc').sel(bus=BUS, snapshot=sl)
t=xr.open_dataset(O+'GB_ETYS2024_line_thermal_2024.nc').sel(line=LINE, snapshot=sl2)
x2=pd.DatetimeIndex(t.snapshot.values)
x=pd.DatetimeIndex(d.snapshot.values)
TX,TX2,GR='#191919','#666666','#e6e6e6'
S=['#257de0','#f47230','#00b894','#f2a600']
plt.rcParams.update({'font.size':9,'axes.edgecolor':GR,'axes.labelcolor':TX2,'xtick.color':TX2,'ytick.color':TX2,'text.color':TX})
fig,ax=plt.subplots(2,2,figsize=(12,7.4))
def style(a,title,unit):
    a.set_title(title,loc='left',fontsize=10,color=TX,fontweight='bold'); a.set_ylabel(unit)
    a.grid(axis='y',color=GR,lw=0.6); a.spines[['top','right']].set_visible(False); a.tick_params(length=0)
    a.xaxis.set_major_locator(md.DayLocator()); a.xaxis.set_major_formatter(md.DateFormatter('%a %d'))
# a: demand stack
comp=[('base_residential','Base residential'),('base_commercial','Base commercial'),('base_industrial','Base industrial'),('heating_elec_2024','Electric heating (2024 stock)')]
ys=[d[c].values for c,_ in comp]
a=ax[0,0]; a.stackplot(x,ys,colors=S,labels=[l for _,l in comp],edgecolor='white',linewidth=0.6)
style(a,f'(a) Electric demand at bus {BUS} by component, 15–21 Jan 2024','MW'); a.legend(loc='upper left',ncol=2,frameon=False,fontsize=8)
a.set_ylim(0,d.total_electric_demand.max()*1.35)
# b: weather
a=ax[0,1]; a.plot(x,w.T2m,color=S[0],lw=2); style(a,f'(b) Air temperature at 2 m, bus {BUS}, same week','°C')
a.axhline(0,color=TX2,lw=0.6)
# c: ratings
a=ax[1,0]; a.plot(x2,t.s_dynamic,color=S[0],lw=2,label='Dynamic rating (IEEE 738)')
a.plot(x2,t.s_static,color=TX2,lw=1.5,ls='--',label='ETYS seasonal rating')
a.plot(x2,abs(t.p_flow),color=S[1],lw=2,label='Flow (2024 replay)')
style(a,f'(c) Line {LINE.split("_")[1]} (400 kV overhead), 29 Jul – 4 Aug 2024','MVA'); a.legend(loc='upper left',frameon=False,fontsize=8,ncol=3); a.set_ylim(0,max(t.s_dynamic.max(),t.s_static.max())*1.2)
# d: conductor temperature
a=ax[1,1]; a.plot(x2,t.T_conductor,color=S[1],lw=2,label='Conductor'); a.plot(x2,t.Ta,color=S[0],lw=2,label='Ambient at limiting span')
style(a,'(d) Conductor temperature, same line and week','°C'); a.legend(loc='upper left',frameon=False,fontsize=8,ncol=2); a.set_ylim(min(0,float(t.Ta.min())-2),float(t.T_conductor.max())*1.25)
fig.suptitle('Example output from the 2024 model (hourly, UTC)',x=0.01,ha='left',fontsize=12,fontweight='bold')
fig.tight_layout(rect=(0,0,1,0.96))
fig.savefig('/home/user/Whole-Energy-Water-Nexus-UK-Model/docs/figures/example_week.png',dpi=200,facecolor='white')
print(d[[c for c,_ in comp]+['cooling','total_electric_demand','hp_full_elec','heat_res_space']].to_dataframe().drop(columns='bus').round(1).iloc[::24].head(4).to_string())
print(w[['T2m','RH','GHI','wind2m']].to_dataframe().drop(columns=['bus','elevation']).round(1).iloc[[0,12]].to_string())
print(float(w.elevation), str(t.conductor.values), float(t.s_static.max()), float(t.s_dynamic.min()), float(t.s_dynamic.max()))
